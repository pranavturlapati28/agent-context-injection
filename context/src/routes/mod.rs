pub mod health;
use crate::{AppState};
use axum::Router;

use health::health_router;

pub fn router() -> Router<AppState> {
    Router::new().merge(health_router())
}