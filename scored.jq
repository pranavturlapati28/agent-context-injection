# Per-round scoring health from a saved trace:
#   jq -f scored.jq .knowledge/traces/<walk_id>.json
#
# `lost` is the field to read first — candidates the judge was shown and
# returned no score for. Non-zero means it isn't engaging with the listing,
# and the scores below it aren't worth interpreting yet.
[ .trace[] | select(.event == "Scored") ]
| map({
    round,
    offered: (.offered // (.candidates | length)),
    scored: (.candidates | length),
    lost: ((.offered // (.candidates | length)) - (.candidates | length)),
    taken,
    scores: [ .candidates[]
              | "\(.from) --\(.via)--> \(.cue) = \(.score)  \(if .why == "" or .why == null then "(no reason given)" else .why end)" ]
  })
