use std::env;
use std::path::{Path, PathBuf};

pub struct Config {
    pub root: PathBuf,
}

impl Config {
    /// Resolves the project root a command should operate on. This is the
    /// path passed to Knowledge::init/open — it joins `.knowledge` itself,
    /// so `root` here is the project root, not the store directory.
    ///
    /// An explicit `--root` flag or KNOWLEDGE_ROOT env var wins outright.
    /// Otherwise, walk up from the current directory looking for an
    /// existing `.knowledge` (same as git finding `.git`), so commands work
    /// from any subdirectory of the project, not just the exact root.
    /// If nothing's found (e.g. `init`, where no store exists yet), fall
    /// back to the current directory itself.
    pub fn resolve(root_arg: Option<PathBuf>) -> Self {
        if let Some(root) = root_arg {
            return Config { root };
        }
        if let Ok(root) = env::var("KNOWLEDGE_ROOT") {
            return Config { root: PathBuf::from(root) };
        }

        let cwd = env::current_dir().expect("failed to read current directory");
        let root = find_root(&cwd).unwrap_or(cwd);
        Config { root }
    }
}

/// Walks upward from `start` looking for a directory containing `.knowledge`.
fn find_root(start: &Path) -> Option<PathBuf> {
    let mut dir = start;
    loop {
        if dir.join(".knowledge").exists() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
}

