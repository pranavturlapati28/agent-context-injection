use std::fmt;

use crate::context::Context;
use crate::cue::{Cue, Status, Validity};
use crate::edge::EdgeType;

#[derive(Debug)]
pub enum ValidationError {
    SelfReferentialEdge {
        cue_id: String,
        edge_type: EdgeType,
    },
    InvalidWindow {
        cue_id: String,
        start: String,
        end: String,
    },
    SupersededWithoutClosedWindow {
        cue_id: String,
    },
    PropositionSourceOutOfBounds {
        cue_id: String,
        proposition_index: usize,
        src: usize,
        ground_truth_len: usize,
    },
    SupersededWithoutEdge {
        cue_id: String,
    },
    TooManyTargets {
        cue_id: String,
        edge_type: EdgeType,
        count: usize,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationError::SelfReferentialEdge { cue_id, edge_type } => {
                write!(
                    f,
                    "cue {cue_id} has a {edge_type:?} edge pointing at itself"
                )
            }
            ValidationError::InvalidWindow { cue_id, start, end } => {
                write!(
                    f,
                    "cue {cue_id}'s validity window starts ({start}) after it ends ({end})"
                )
            }
            ValidationError::SupersededWithoutClosedWindow { cue_id } => {
                write!(
                    f,
                    "cue {cue_id} is superseded but its validity window isn't closed"
                )
            }
            ValidationError::PropositionSourceOutOfBounds {
                cue_id,
                proposition_index,
                src,
                ground_truth_len,
            } => {
                write!(
                    f,
                    "cue {cue_id}'s proposition {proposition_index} cites src {src}, but ground_truth only has {ground_truth_len} entries"
                )
            }
            ValidationError::SupersededWithoutEdge { cue_id } => {
                write!(
                    f,
                    "cue {cue_id} is superseded but has no SupersededBy edge to its replacement"
                )
            }
            ValidationError::TooManyTargets {
                cue_id,
                edge_type,
                count,
            } => {
                write!(
                    f,
                    "cue {cue_id} has {count} {edge_type:?} targets, expected at most 1"
                )
            }
        }
    }
}

impl std::error::Error for ValidationError {}

pub fn check_self_referential_edges(cue: &Cue) -> Result<(), ValidationError> {
    for (edge_type, targets) in &cue.edges {
        if targets.iter().any(|t| t == &cue.id) {
            return Err(ValidationError::SelfReferentialEdge {
                cue_id: cue.id.clone(),
                edge_type: *edge_type,
            });
        }
    }
    Ok(())
}

pub fn check_validity_window(cue: &Cue) -> Result<(), ValidationError> {
    if let Validity::Window {
        start,
        end: Some(end),
    } = &cue.valid
    {
        if start > end {
            return Err(ValidationError::InvalidWindow {
                cue_id: cue.id.clone(),
                start: start.to_rfc3339(),
                end: end.to_rfc3339(),
            });
        }
    }
    Ok(())
}

pub fn check_superseded_closed_window(cue: &Cue) -> Result<(), ValidationError> {
    if cue.status == Status::Superseded {
        let closed = matches!(cue.valid, Validity::Window { end: Some(_), .. });
        if !closed {
            return Err(ValidationError::SupersededWithoutClosedWindow {
                cue_id: cue.id.clone(),
            });
        }
    }
    Ok(())
}

pub fn check_superseded_has_edge(cue: &Cue) -> Result<(), ValidationError> {
    if cue.status == Status::Superseded {
        let has_edge = cue
            .edges
            .get(&EdgeType::SupersededBy)
            .is_some_and(|targets| !targets.is_empty());
        if !has_edge {
            return Err(ValidationError::SupersededWithoutEdge {
                cue_id: cue.id.clone(),
            });
        }
    }
    Ok(())
}

pub fn check_supersedes_cardinality(cue: &Cue) -> Result<(), ValidationError> {
    for ty in [EdgeType::Supersedes, EdgeType::SupersededBy] {
        if let Some(targets) = cue.edges.get(&ty) {
            if targets.len() > 1 {
                return Err(ValidationError::TooManyTargets {
                    cue_id: cue.id.clone(),
                    edge_type: ty,
                    count: targets.len(),
                });
            }
        }
    }
    Ok(())
}

pub fn check_proposition_sources_in_bounds(context: &Context) -> Result<(), ValidationError> {
    for (i, prop) in context.propositions.iter().enumerate() {
        if prop.src >= context.ground_truth.len() {
            return Err(ValidationError::PropositionSourceOutOfBounds {
                cue_id: context.cue_id.clone(),
                proposition_index: i,
                src: prop.src,
                ground_truth_len: context.ground_truth.len(),
            });
        }
    }
    Ok(())
}
