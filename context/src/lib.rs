use axum::Router;
pub mod config;
pub mod routes;
pub use config::Config;

use routes::router;


#[derive(Clone)]
pub struct AppState {
}

pub fn app(state: AppState) -> Router {
    Router::new().merge(router()).with_state(state)
}
