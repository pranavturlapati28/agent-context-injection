use std::env;

pub struct Config {
    pub port: u16,
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            port: env::var("API_PORT")
                .unwrap_or_else(|_| "8000".into())
                .parse::<u16>()
                .expect("POST missing"),
        }
    }
}
