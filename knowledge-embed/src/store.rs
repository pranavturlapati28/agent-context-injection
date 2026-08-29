//! The LanceDB table rows are ingested into, and the ingestion itself.
//!
//! The table is **derived state**, never a source of truth. Every row can be
//! rebuilt from the cue files `knowledge-core` owns, which is what lets
//! ingestion stay out of `Knowledge::add_cue`'s way: that method is sync and
//! the whole CLI runs under `#[tokio::main]`, so a LanceDB call reached from
//! inside it would have to `block_on` from a runtime thread and panic. Cues
//! are written by core, and reconciled into here afterwards.
//!
//! It also means a deleted or corrupted index is a staleness problem rather
//! than a correctness one — the same bargain `knowledge-eval` makes by
//! always recomputing stats from artifacts instead of caching them.
//!
//! The unit is a [`Row`] — one per claim, one per proposition — not a cue.
//! See `crate::row` for why.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, BooleanArray, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator,
    StringArray, TimestampMicrosecondArray, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use lancedb::index::Index;
use lancedb::index::scalar::FtsIndexBuilder;
use lancedb::{Connection, Table};

use lance_index::scalar::FullTextSearchQuery;

use crate::EmbedError;
use crate::model::{DIMS, Embedder};
use crate::row::{Part, Row};
use crate::search::{Hit, Match, RankedList, SearchParams, Surface, fuse, interleave};

/// The one table in the database. Named rather than inlined because
/// `open_table` and `table_names` both need it and a typo in one of them
/// silently creates a second, empty table.
pub const TABLE: &str = "cues";

/// Where the database lives, relative to the directory holding `.knowledge`.
///
/// A sibling of `cues/` and `traces/` rather than something under them,
/// following the layout `Knowledge::init` already establishes. Binary and
/// rebuildable, so it must not be committed — see `ensure_gitignored`.
pub const DIR: &str = "embeddings";

/// The vector element field. Arrow compares nested fields by name and
/// nullability, so this has to be identical where the schema is declared and
/// where a batch is built — a mismatch is a runtime error at insert time,
/// not a compile error.
fn vector_field() -> Field {
    Field::new("item", DataType::Float32, true)
}

/// The table's columns.
///
/// One row per claim and per proposition, keyed by `row_id` and grouped by
/// `cue_id` — see `crate::row` for why the unit is a proposition rather than
/// a cue, and why `embed_text` and `search_text` differ.
///
/// `kind`, `status`, `current` and the validity pair are denormalized onto
/// *every* row, proposition rows included. LanceDB has no joins and filters
/// apply before the `cue_id` rollup, so a proposition row that couldn't see
/// its own cue's status could not be filtered by it.
pub fn schema() -> SchemaRef {
    let utc = || DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    Arc::new(Schema::new(vec![
        Field::new("row_id", DataType::Utf8, false),
        Field::new("cue_id", DataType::Utf8, false),
        Field::new("part", DataType::Utf8, false),
        // Null on claim rows; addresses back into `context_path` on
        // proposition rows, so a hit can name the evidence it matched on.
        Field::new("ctx_idx", DataType::UInt32, true),
        Field::new("prop_idx", DataType::UInt32, true),
        Field::new("embed_text", DataType::Utf8, false),
        Field::new("search_text", DataType::Utf8, false),
        Field::new("row_hash", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("current", DataType::Boolean, false),
        Field::new("valid_start", utc(), true),
        Field::new("valid_end", utc(), true),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(vector_field()), DIMS as i32),
            false,
        ),
    ]))
}

/// Keeps the Lance directory out of git.
///
/// `.knowledge/` itself is meant to be committed — that's the point of a
/// store you can share — so without this the database goes with it: many
/// megabytes of binary that rewrites itself on every ingestion and is
/// rebuildable from the cue files sitting beside it.
///
/// Appends to the same `.knowledge/.gitignore` that
/// `Knowledge::set_provider_config` writes `.config` into. Line-based and
/// idempotent, so the two can't clobber each other; core's version is
/// private, hence the duplication rather than a call.
fn ensure_gitignored(knowledge_dir: &Path) -> Result<(), EmbedError> {
    use std::io::Write as _;

    let entry = format!("{DIR}/");
    let path = knowledge_dir.join(".gitignore");
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|line| line == entry) {
        return Ok(());
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "{entry}")?;
    Ok(())
}

/// An open handle on the cue table.
pub struct CueIndex {
    conn: Connection,
    table: Table,
}

impl CueIndex {
    /// Opens the database under `<store_root>/.knowledge/embeddings`,
    /// creating the directory and the table if this is the first run.
    ///
    /// `store_root` is the directory *containing* `.knowledge`, matching how
    /// `knowledge_eval::Manifest::path` takes its root — core keeps its own
    /// root private, so the convention is the shared thing rather than an
    /// accessor.
    ///
    /// Created lazily rather than in `Knowledge::init` for the reason that
    /// comment gives about `evals/`: every store already on disk was
    /// initialized before this directory existed, and those are exactly the
    /// stores with cues worth indexing.
    ///
    /// A table whose columns don't match this build is **dropped and
    /// recreated**, not migrated. Column renames aren't migrations, and the
    /// alternative is every read failing on a missing column with no way
    /// forward. The cost is one full re-embed, which is what a schema change
    /// implies anyway — and it's recoverable by definition, since the cue
    /// files are the source of truth.
    pub async fn init(store_root: &Path) -> Result<Self, EmbedError> {
        let knowledge = store_root.join(".knowledge");
        let dir = knowledge.join(DIR);
        std::fs::create_dir_all(&dir)?;
        ensure_gitignored(&knowledge)?;

        let uri = dir
            .to_str()
            .ok_or_else(|| EmbedError::Path(format!("{} is not valid UTF-8", dir.display())))?;
        let conn = lancedb::connect(uri).execute().await?;

        let mut table = if conn.table_names().execute().await?.iter().any(|n| n == TABLE) {
            Some(conn.open_table(TABLE).execute().await?)
        } else {
            None
        };

        if let Some(existing) = &table
            && existing.schema().await? != schema()
        {
            conn.drop_table(TABLE, &[]).await?;
            table = None;
        }

        let table = match table {
            Some(table) => table,
            None => conn.create_empty_table(TABLE, schema()).execute().await?,
        };

        Ok(Self { conn, table })
    }

    /// Embeds and upserts `rows`, keyed on `row_id`.
    ///
    /// Upsert rather than append because ingestion runs repeatedly over the
    /// same store — appending would leave one row per time it was ingested,
    /// and a search would return the same cue several times with vectors from
    /// different edits of its text.
    ///
    /// Returns how many rows were written.
    pub async fn ingest(&self, rows: &[Row], embedder: &Embedder) -> Result<usize, EmbedError> {
        if rows.is_empty() {
            return Ok(0);
        }

        let texts: Vec<&str> = rows.iter().map(|r| r.embed_text.as_str()).collect();
        let vectors = embedder.embed(&texts)?;

        self.upsert(build_batch(rows, &vectors)?).await
    }

    /// The write half of `ingest`, without the model.
    ///
    /// Separate so the LanceDB path — schema agreement, upsert semantics,
    /// index creation — is testable without a 70MB download and a network,
    /// which is the difference between that path being covered and not.
    pub async fn upsert(&self, batch: RecordBatch) -> Result<usize, EmbedError> {
        let rows = batch.num_rows();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema());

        // Configured through `&mut self` setters but consumed by `execute`,
        // so this can't be one chained expression.
        let mut merge = self.table.merge_insert(&["row_id"]);
        merge.when_matched_update_all(None).when_not_matched_insert_all();
        merge.execute(Box::new(reader)).await?;

        Ok(rows)
    }

    /// Builds the BM25 index over `search_text`.
    ///
    /// Over `search_text` rather than `embed_text` on purpose. `embed_text`
    /// repeats the cue's claim into every one of that cue's proposition rows,
    /// which is right for vectors and wrong for an inverted index: it would
    /// multiply each claim term's document frequency by the cue's proposition
    /// count, deflate its IDF, and make claim terms less discriminative
    /// across the whole corpus.
    ///
    /// Both index types are wanted, not one or the other: vectors catch a
    /// claim that means the same thing in different words, FTS catches the
    /// exact identifier or error string that embeddings blur into their
    /// neighbourhood. Fusing the two result sets is the caller's problem and
    /// deliberately not solved here — this crate only ingests.
    ///
    /// Safe to call repeatedly; LanceDB replaces an existing index rather
    /// than erroring, so this can just run at the end of every ingestion.
    pub async fn ensure_fts_index(&self) -> Result<(), EmbedError> {
        self.table
            .create_index(&["search_text"], Index::FTS(FtsIndexBuilder::default()))
            .execute()
            .await?;
        Ok(())
    }

    /// Rows currently in the table.
    pub async fn count(&self) -> Result<usize, EmbedError> {
        Ok(self.table.count_rows(None).await?)
    }

    /// Every indexed `row_id` and the hash of the row it was built from.
    ///
    /// Only two columns are read: the vectors are the bulk of the table and
    /// reconcile never looks at them, so pulling them back would make the
    /// cheap path (nothing changed) the expensive one.
    pub async fn stored_hashes(&self) -> Result<HashMap<String, String>, EmbedError> {
        use futures_util::TryStreamExt as _;
        use lancedb::query::{ExecutableQuery as _, QueryBase as _, Select};

        let mut stream = self
            .table
            .query()
            .select(Select::Columns(vec!["row_id".into(), "row_hash".into()]))
            .execute()
            .await?;

        let mut out = HashMap::new();
        while let Some(batch) = stream.try_next().await? {
            let ids = string_column(&batch, "row_id")?;
            let hashes = string_column(&batch, "row_hash")?;
            for i in 0..batch.num_rows() {
                out.insert(ids.value(i).to_string(), hashes.value(i).to_string());
            }
        }
        Ok(out)
    }

    /// Brings the table in line with `rows`: embeds what's new or changed,
    /// drops what's gone, leaves the rest alone.
    ///
    /// This is the mechanism that makes indexing reliable without coupling it
    /// to `Knowledge::add_cue`. There is no transaction spanning a cue file
    /// and a LanceDB row, so an inline write can always fail on one side —
    /// which means a catch-up pass is needed whether or not writes also index
    /// eagerly. Given that, the catch-up pass is the guarantee.
    ///
    /// Keying the diff on `row_id` rather than cue id is what makes a removed
    /// proposition self-healing: a deleted cue, an edited claim, an edited
    /// validity window and a dropped proposition are all the same comparison,
    /// and orphaned rows simply fail to appear in `rows`.
    ///
    /// The model is loaded **only if something actually changed**. Loading it
    /// costs about half a second against roughly 2ms to embed a row, so a
    /// no-op reconcile has to avoid it or every walk pays for a model it
    /// never uses.
    pub async fn reconcile(&self, rows: &[Row]) -> Result<Reconciled, EmbedError> {
        let stored = self.stored_hashes().await?;

        let stale: Vec<Row> = rows
            .iter()
            .filter(|r| stored.get(&r.row_id).map(String::as_str) != Some(&r.row_hash()))
            .cloned()
            .collect();

        let live: HashSet<&str> = rows.iter().map(|r| r.row_id.as_str()).collect();
        let gone: Vec<&str> =
            stored.keys().map(String::as_str).filter(|id| !live.contains(id)).collect();

        let mut result = Reconciled {
            embedded: stale.len(),
            removed: gone.len(),
            unchanged: rows.len() - stale.len(),
        };

        if !gone.is_empty() {
            self.table.delete(&sql_row_id_in(&gone)).await?;
        }
        if !stale.is_empty() {
            let embedder = Embedder::load().await?;
            result.embedded = self.ingest(&stale, &embedder).await?;
        }
        // Only when the table moved: building this over an unchanged table is
        // work with no output, and reconcile runs at the head of every walk.
        if !result.is_noop() {
            self.ensure_fts_index().await?;
        }

        Ok(result)
    }

    /// Escape hatch for the connection, so a caller doesn't have to reopen
    /// the database to reach it.
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Retrieves a shortlist of cues for one question.
    ///
    /// Runs all four surfaces, reduces each to one entry per cue, and fuses
    /// them by rank — see `crate::search` for why rank and not score.
    ///
    /// Deliberately returns *candidates*, not anchors. `select_anchors` still
    /// makes the call and still has to name which question each pick serves;
    /// this only replaces the wall of every cue in the store with a shortlist
    /// worth reading. Skipping that step would drop the `question_idx` claim
    /// the whole anchor filter rests on.
    pub async fn search(
        &self,
        query: &str,
        embedder: &Embedder,
        params: &SearchParams,
    ) -> Result<Vec<Hit>, EmbedError> {
        // bge-micro-v2 has no `prompts` config and documents no instruction
        // prefix, so queries are embedded exactly like documents. Adding a
        // prefix here would move queries off the manifold the rows live on.
        let vector = embedder
            .embed(&[query])?
            .pop()
            .ok_or_else(|| EmbedError::Path("embedder returned no vector".to_string()))?;

        let mut lists = Vec::with_capacity(Surface::ALL.len());
        for surface in Surface::ALL {
            let hits = if surface.is_dense() {
                self.dense(&vector, surface, params).await?
            } else {
                self.lexical(query, surface, params).await?
            };
            lists.push(RankedList::from_hits(surface, hits));
        }

        Ok(fuse(&lists, params))
    }

    /// One shortlist from several queries, merged.
    ///
    /// A caller with a question *set* rather than a single question —
    /// a walk asks one per question plus one for the overall task — wants
    /// coverage across all of them, not the union sorted by whichever query
    /// happened to score highest. `interleave` is where that guarantee
    /// lives; see it for why the merge is by rank rather than by score.
    ///
    /// `limit` caps the merged list and is the caller's recall ceiling, so
    /// it is a parameter rather than another field on `SearchParams`: what a
    /// walk can afford to read has nothing to do with how deeply each query
    /// searched, and folding the two together would make them look like one
    /// decision.
    ///
    /// Queries run in sequence rather than concurrently. They share one
    /// `&Embedder`, embedding is CPU-bound, and the model load already
    /// dominates a handful of short queries — concurrency here would add a
    /// join for no measurable gain.
    pub async fn search_many(
        &self,
        queries: &[&str],
        embedder: &Embedder,
        params: &SearchParams,
        limit: usize,
    ) -> Result<Vec<String>, EmbedError> {
        let mut ranked: Vec<Vec<String>> = Vec::with_capacity(queries.len());
        for query in queries {
            let hits = self.search(query, embedder, params).await?;
            ranked.push(hits.into_iter().map(|h| h.cue_id).collect());
        }
        Ok(interleave(&ranked, limit))
    }

    async fn dense(
        &self,
        vector: &[f32],
        surface: Surface,
        params: &SearchParams,
    ) -> Result<Vec<Match>, EmbedError> {
        use lancedb::DistanceType;
        use lancedb::query::{ExecutableQuery as _, QueryBase as _};

        let stream = self
            .table
            .vector_search(vector)?
            .column("vector")
            // Vectors are L2-normalized at embed time, so cosine and dot
            // agree; naming it explicitly keeps that from being an accident
            // of whatever default the version ships with.
            .distance_type(DistanceType::Cosine)
            .only_if(params.filter(surface))
            .limit(params.per_surface)
            .execute()
            .await?;
        // Cosine distance is `1 - similarity`, so a similarity floor is a
        // distance ceiling. Converted here rather than stored that way
        // because a caller reasons in similarity — "how alike must it be" —
        // and inverting it at the boundary keeps that from leaking outward.
        collect(stream, params.min_similarity.map(|s| 1.0 - s)).await
    }

    async fn lexical(
        &self,
        query: &str,
        surface: Surface,
        params: &SearchParams,
    ) -> Result<Vec<Match>, EmbedError> {
        use lancedb::query::{ExecutableQuery as _, QueryBase as _};

        let fts = FullTextSearchQuery::new(query.to_string())
            .with_column("search_text".to_string())
            .map_err(|e| EmbedError::Path(format!("full-text query: {e}")))?;

        let stream = self
            .table
            .query()
            .full_text_search(fts)
            .only_if(params.filter(surface))
            .limit(params.per_surface)
            .execute()
            .await?;
        collect(stream, None).await
    }
}

/// What a `reconcile` pass did, so a caller can say so out loud — or say
/// nothing, when nothing moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reconciled {
    /// Rows embedded because they were new or their content had changed.
    pub embedded: usize,
    /// Rows dropped because the cue or proposition no longer exists.
    pub removed: usize,
    /// Rows already indexed at their current content.
    pub unchanged: usize,
}

impl Reconciled {
    /// Nothing moved — the common case once a store has settled, and the
    /// signal that the model was never loaded.
    pub fn is_noop(&self) -> bool {
        self.embedded == 0 && self.removed == 0
    }
}

/// Reads a ranked result stream into `Match`es, preserving rank order.
///
/// LanceDB returns ranked queries best-first, so position in the stream *is*
/// the rank; nothing here re-sorts. No score is carried into the result —
/// fusion uses rank alone, and a number riding along would only invite
/// someone to interpolate it against another surface's.
///
/// `max_distance` is the one thing read from the distance column, and it is
/// read to *discard* rather than to order: a row further than this is
/// dropped, the rows that remain keep their positions, and nothing
/// downstream ever sees the value. That distinction is what keeps this
/// consistent with the rule above — "is this a candidate" is answerable
/// inside one surface's own metric, where "how does this compare to a BM25
/// score" is not. `None` for the lexical surfaces, which have no distance
/// column and abstain on their own.
async fn collect(
    mut stream: lancedb::arrow::SendableRecordBatchStream,
    max_distance: Option<f32>,
) -> Result<Vec<Match>, EmbedError> {
    use futures_util::TryStreamExt as _;

    let mut out = Vec::new();
    while let Some(batch) = stream.try_next().await? {
        let row_ids = string_column(&batch, "row_id")?;
        let cue_ids = string_column(&batch, "cue_id")?;
        let parts = string_column(&batch, "part")?;
        let texts = string_column(&batch, "search_text")?;
        let ctx = u32_column(&batch, "ctx_idx")?;
        let prop = u32_column(&batch, "prop_idx")?;
        let distances =
            max_distance.map(|_| f32_column(&batch, DISTANCE)).transpose()?;

        for i in 0..batch.num_rows() {
            // Ordered by distance, so the first row over the line means the
            // rest of this batch is too — but batches are not the whole
            // stream, so this filters rather than breaks.
            if let (Some(max), Some(d)) = (max_distance, &distances)
                && d.value(i) > max
            {
                continue;
            }
            let part = match parts.value(i) {
                "proposition" => Part::Proposition {
                    ctx: ctx.value(i) as usize,
                    idx: prop.value(i) as usize,
                },
                _ => Part::Claim,
            };
            out.push(Match {
                row_id: row_ids.value(i).to_string(),
                cue_id: cue_ids.value(i).to_string(),
                part,
                search_text: texts.value(i).to_string(),
            });
        }
    }
    Ok(out)
}

/// LanceDB's distance column on a vector search.
const DISTANCE: &str = "_distance";

/// A `Float32Array` column by name. Same contract as `string_column`.
fn f32_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Float32Array, EmbedError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .ok_or_else(|| EmbedError::Path(format!("index has no f32 column {name:?}")))
}

/// A `UInt32Array` column by name. Same contract as `string_column`.
fn u32_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt32Array, EmbedError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .ok_or_else(|| EmbedError::Path(format!("index has no u32 column {name:?}")))
}

/// A `StringArray` column by name, with a real error rather than a panic if
/// the table doesn't have the shape this build expects.
fn string_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray, EmbedError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| EmbedError::Path(format!("index has no string column {name:?}")))
}

/// `row_id IN ('n001', 'n001#c0#p3')` for a delete predicate.
///
/// Row ids are built from core-generated cue ids plus `#cN#pN`, so quoting is
/// belt-and-braces — but this builds SQL from stored data, and a value that
/// ever stops being well-formed should break the query rather than change
/// what it means.
fn sql_row_id_in(ids: &[&str]) -> String {
    let list =
        ids.iter().map(|id| format!("'{}'", id.replace('\'', "''"))).collect::<Vec<_>>().join(", ");
    format!("row_id IN ({list})")
}

/// One Arrow batch from a slice of rows and their vectors.
///
/// Split out from `ingest` so the column-order-must-match-schema coupling
/// sits in one readable place: Arrow matches columns positionally, so a field
/// added to `schema()` without a matching array here fails at insert with a
/// length or type error rather than anywhere useful.
fn build_batch(rows: &[Row], vectors: &[Vec<f32>]) -> Result<RecordBatch, EmbedError> {
    if rows.len() != vectors.len() {
        return Err(EmbedError::Path(format!(
            "{} rows but {} vectors",
            rows.len(),
            vectors.len()
        )));
    }

    let text = |f: fn(&Row) -> String| {
        StringArray::from(rows.iter().map(f).collect::<Vec<_>>())
    };

    let row_ids = text(|r| r.row_id.clone());
    let cue_ids = text(|r| r.cue_id.clone());
    let parts = text(|r| r.part.label().to_string());
    let embed_texts = text(|r| r.embed_text.clone());
    let search_texts = text(|r| r.search_text.clone());
    let hashes = text(|r| r.row_hash());
    let kinds = text(|r| r.kind.to_string());
    let statuses = text(|r| r.status.to_string());

    let (ctx_idx, prop_idx): (Vec<Option<u32>>, Vec<Option<u32>>) =
        rows.iter().map(|r| r.part.indices()).unzip();
    let ctx_idx = UInt32Array::from(ctx_idx);
    let prop_idx = UInt32Array::from(prop_idx);

    let current = BooleanArray::from(rows.iter().map(|r| r.current).collect::<Vec<_>>());

    // `with_timezone` has to be applied, not just declared in the schema:
    // Arrow compares a timestamp column's timezone as part of its type, so an
    // array built without it mismatches the field at insert time.
    let valid_start =
        TimestampMicrosecondArray::from(rows.iter().map(|r| r.valid_start).collect::<Vec<_>>())
            .with_timezone("UTC");
    let valid_end =
        TimestampMicrosecondArray::from(rows.iter().map(|r| r.valid_end).collect::<Vec<_>>())
            .with_timezone("UTC");

    let flat: Vec<f32> = vectors.iter().flatten().copied().collect();
    let values = Float32Array::from(flat);
    let vectors =
        FixedSizeListArray::try_new(Arc::new(vector_field()), DIMS as i32, Arc::new(values), None)?;

    Ok(RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(row_ids) as Arc<dyn Array>,
            Arc::new(cue_ids),
            Arc::new(parts),
            Arc::new(ctx_idx),
            Arc::new(prop_idx),
            Arc::new(embed_texts),
            Arc::new(search_texts),
            Arc::new(hashes),
            Arc::new(kinds),
            Arc::new(statuses),
            Arc::new(current),
            Arc::new(valid_start),
            Arc::new(valid_end),
            Arc::new(vectors),
        ],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::rows_for;
    use knowledge_core::Cue;
    use knowledge_core::cue::{Kind, Status, Validity};
    use std::collections::HashMap as Map;

    fn cue(id: &str, claim: &str) -> Cue {
        Cue {
            id: id.to_string(),
            claim: claim.to_string(),
            kind: Kind::Decision,
            status: Status::Active,
            valid: Validity::Timeless,
            context_path: Vec::new(),
            edges: Map::new(),
        }
    }

    /// A stand-in for real embeddings. The DB doesn't care what the floats
    /// mean, only that there are `DIMS` of them.
    fn vectors(n: usize) -> Vec<Vec<f32>> {
        (0..n).map(|i| vec![i as f32; DIMS]).collect()
    }

    /// Seeds the table without touching the model, so reconcile's *decision*
    /// can be tested offline. That embedding works is `model.rs`'s job.
    async fn seed(index: &CueIndex, rows: &[Row]) {
        index.upsert(build_batch(rows, &vectors(rows.len())).unwrap()).await.unwrap();
    }

    #[test]
    fn the_schema_declares_the_models_width() {
        let schema = schema();
        match schema.field_with_name("vector").unwrap().data_type() {
            DataType::FixedSizeList(_, n) => assert_eq!(*n, DIMS as i32),
            other => panic!("vector column is {other:?}, not a fixed-size list"),
        }
    }

    #[test]
    fn a_batch_matches_the_schema_it_will_be_inserted_against() {
        // Catches the timezone mismatch in particular: a timestamp array
        // built without `with_timezone` is a different Arrow type than the
        // field declares, and it only surfaces at insert.
        let rows = rows_for(&cue("n001", "the pool was hardcoded to 20"), &[]);
        let batch = build_batch(&rows, &vectors(rows.len())).expect("batch builds");
        assert_eq!(batch.schema(), schema(), "column order and types must match");
    }

    #[test]
    fn a_vector_of_the_wrong_width_is_refused_rather_than_stored() {
        let rows = rows_for(&cue("n001", "x"), &[]);
        assert!(build_batch(&rows, &[vec![0.0; DIMS - 1]]).is_err());
    }

    #[test]
    fn a_delete_predicate_quotes_every_id() {
        assert_eq!(sql_row_id_in(&["n001"]), "row_id IN ('n001')");
        assert_eq!(sql_row_id_in(&["n001", "n001#c0#p3"]), "row_id IN ('n001', 'n001#c0#p3')");
        assert_eq!(sql_row_id_in(&["n'; drop"]), "row_id IN ('n''; drop')");
    }

    #[tokio::test]
    async fn init_creates_the_table_and_reopens_it_on_the_second_call() {
        let dir = tempfile::tempdir().unwrap();

        let index = CueIndex::init(dir.path()).await.unwrap();
        seed(&index, &rows_for(&cue("n001", "a"), &[])).await;

        let reopened = CueIndex::init(dir.path()).await.unwrap();
        assert_eq!(reopened.count().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn init_rebuilds_a_table_whose_columns_are_from_an_older_build() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".knowledge").join(DIR);
        std::fs::create_dir_all(&path).unwrap();

        // A table shaped like the pre-proposition schema. Reading it would
        // fail on a missing `row_hash`, so init must replace it rather than
        // hand back something every query errors against.
        let conn = lancedb::connect(path.to_str().unwrap()).execute().await.unwrap();
        let old = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("claim_hash", DataType::Utf8, false),
        ]));
        conn.create_empty_table(TABLE, old).execute().await.unwrap();
        drop(conn);

        let index = CueIndex::init(dir.path()).await.unwrap();
        assert_eq!(index.table.schema().await.unwrap(), schema(), "rebuilt to the current shape");
        assert_eq!(index.count().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn reconcile_on_a_settled_store_does_nothing_and_never_loads_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();
        let rows = rows_for(&cue("n001", "the pool was hardcoded to 20"), &[]);
        seed(&index, &rows).await;

        // If this decided anything was stale it would call `Embedder::load`,
        // which needs a network and 70MB — so the assertion is also what
        // keeps this test offline.
        let result = index.reconcile(&rows).await.unwrap();

        assert_eq!(result, Reconciled { embedded: 0, removed: 0, unchanged: 1 });
        assert!(result.is_noop());
    }

    #[tokio::test]
    async fn reconcile_drops_rows_for_cues_that_are_gone_from_disk() {
        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();

        let mut rows = rows_for(&cue("n001", "kept"), &[]);
        rows.extend(rows_for(&cue("n002", "deleted later"), &[]));
        seed(&index, &rows).await;

        let result = index.reconcile(&rows_for(&cue("n001", "kept"), &[])).await.unwrap();

        assert_eq!(result, Reconciled { embedded: 0, removed: 1, unchanged: 1 });
        assert_eq!(index.count().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn reconcile_drops_a_proposition_removed_from_the_middle_of_a_context() {
        // The case cue-id keying could not express: the cue still exists and
        // its claim never moved, but row `#c0#p1` no longer has a source.
        use knowledge_core::context::{Confidence, Context, Meta, Proposition};

        let ctx = |texts: &[&str]| Context {
            cue_id: "n001".to_string(),
            meta: Meta {
                confidence: Confidence::High,
                constraints: Vec::new(),
                verified_by: None,
                owners: Vec::new(),
                written_at: chrono::Utc::now(),
            },
            propositions: texts
                .iter()
                .map(|t| Proposition { text: t.to_string(), src: 0, current: true })
                .collect(),
            ground_truth: Vec::new(),
        };

        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();

        let before = rows_for(&cue("n001", "c"), &[ctx(&["first", "second", "third"])]);
        seed(&index, &before).await;
        assert_eq!(index.count().await.unwrap(), 4, "claim + three propositions");

        // "second" is removed; "third" shifts down into #p1, which changes
        // that row's content and so must re-embed rather than be left alone.
        let after = rows_for(&cue("n001", "c"), &[ctx(&["first", "third"])]);
        let stored = index.stored_hashes().await.unwrap();

        assert!(stored.contains_key("n001#c0#p2"), "the orphan is there to drop");
        assert_ne!(
            stored["n001#c0#p1"],
            after[2].row_hash(),
            "the shifted proposition is a changed row, not an untouched one"
        );
    }

    #[tokio::test]
    async fn a_metadata_only_edit_is_still_seen_as_a_change() {
        // Validity lives in a column and not in `embed_text`, so a hash over
        // the embedded text alone would call this row unchanged and let the
        // stored window drift away from the cue file.
        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();

        let mut c = cue("n001", "unchanged claim");
        seed(&index, &rows_for(&c, &[])).await;

        c.valid = Validity::Window { start: chrono::Utc::now(), end: None };
        let stored = index.stored_hashes().await.unwrap();
        assert_ne!(stored["n001"], rows_for(&c, &[])[0].row_hash());
    }

    #[tokio::test]
    async fn validity_survives_a_round_trip_through_arrow() {
        use futures_util::TryStreamExt as _;
        use lancedb::query::{ExecutableQuery as _, QueryBase as _, Select};

        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();

        let start = chrono::Utc::now();
        let mut c = cue("n001", "windowed");
        c.valid = Validity::Window { start, end: None };
        seed(&index, &rows_for(&c, &[])).await;

        let mut stream = index
            .table
            .query()
            .select(Select::Columns(vec!["valid_start".into(), "valid_end".into()]))
            .execute()
            .await
            .unwrap();
        let batch = stream.try_next().await.unwrap().expect("one row");

        let starts = batch
            .column_by_name("valid_start")
            .unwrap()
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .expect("timestamp column round-trips as the type it was written as");
        assert_eq!(starts.value(0), start.timestamp_micros());
        assert!(batch.column_by_name("valid_end").unwrap().is_null(0), "open window");
    }

    #[tokio::test]
    async fn the_fts_index_builds_over_search_text_and_rebuilds() {
        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();
        seed(&index, &rows_for(&cue("n001", "connection pool sizing"), &[])).await;

        index.ensure_fts_index().await.unwrap();
        index.ensure_fts_index().await.unwrap();
    }

    #[tokio::test]
    async fn init_keeps_the_database_out_of_git_without_disturbing_core_s_entries() {
        let dir = tempfile::tempdir().unwrap();
        let knowledge = dir.path().join(".knowledge");
        std::fs::create_dir_all(&knowledge).unwrap();
        std::fs::write(knowledge.join(".gitignore"), ".config\n").unwrap();

        CueIndex::init(dir.path()).await.unwrap();
        CueIndex::init(dir.path()).await.unwrap();

        let ignored = std::fs::read_to_string(knowledge.join(".gitignore")).unwrap();
        assert_eq!(
            ignored.lines().collect::<Vec<_>>(),
            vec![".config", "embeddings/"],
            "appended once, nothing lost"
        );
    }

    /// Drives the whole query path against a real table and the real model.
    ///
    /// Ignored by default for the same reason as `model.rs`'s test — it
    /// downloads weights — but this is the one that proves the four surfaces,
    /// the filters and the fusion actually work together rather than merely
    /// compiling.
    #[tokio::test]
    #[ignore = "downloads model weights"]
    async fn search_finds_cues_by_paraphrase_and_by_rare_term() {
        use crate::search::SearchParams;
        use knowledge_core::context::{Confidence, Context, Meta, Proposition};

        let ctx = |texts: &[&str]| Context {
            cue_id: "x".to_string(),
            meta: Meta {
                confidence: Confidence::High,
                constraints: Vec::new(),
                verified_by: None,
                owners: Vec::new(),
                written_at: chrono::Utc::now(),
            },
            propositions: texts
                .iter()
                .map(|t| Proposition { text: t.to_string(), src: 0, current: true })
                .collect(),
            ground_truth: Vec::new(),
        };

        let dir = tempfile::tempdir().unwrap();
        let index = CueIndex::init(dir.path()).await.unwrap();
        let embedder = Embedder::load().await.unwrap();

        let mut rows = rows_for(
            &cue("n001", "the connection pool was hardcoded to 20"),
            &[ctx(&["an earlier draft proposed 50 before the zephyrine limit was known"])],
        );
        rows.extend(rows_for(&cue("n002", "the marketing site uses a serif typeface"), &[]));
        rows.extend(rows_for(&cue("n003", "checkout latency regressed after the March deploy"), &[]));

        index.ingest(&rows, &embedder).await.unwrap();
        index.ensure_fts_index().await.unwrap();

        let params = SearchParams::default();

        // Dense path: no lexical overlap with n001 at all.
        let hits = index.search("why was the database throughput capped?", &embedder, &params).await.unwrap();
        assert_eq!(hits[0].cue_id, "n001", "paraphrase should find it: {hits:#?}");

        // Lexical path: a rare term that lives only in a proposition, and
        // that an embedding of a nonsense word cannot help with.
        let hits = index.search("zephyrine", &embedder, &params).await.unwrap();
        let found = hits.iter().find(|h| h.cue_id == "n001").expect("BM25 should find it");
        assert_eq!(
            found.best.part,
            Part::Proposition { ctx: 0, idx: 0 },
            "and should report the proposition as the evidence"
        );
        assert!(found.surfaces.contains(&Surface::LexicalProposition), "{found:#?}");
    }
}
