//! Persistent Family Hall of Fame (top length, kills, and survival times).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tracing::warn;

const MAX_ENTRIES: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoreRecord {
    pub name: String,
    pub mass: u32,
    pub kills: u32,
    pub survived_secs: u32,
    pub recorded_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HallOfFameSnapshot {
    pub top_length: Vec<ScoreRecord>,
    pub top_kills: Vec<ScoreRecord>,
    pub top_survival: Vec<ScoreRecord>,
}

#[derive(Debug)]
pub struct HighScores {
    path: Option<PathBuf>,
    data: HallOfFameSnapshot,
}

impl HighScores {
    /// Loads existing highscores from `path` if present, or initializes an empty board.
    pub fn load(path: Option<PathBuf>) -> Self {
        let data = path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<HallOfFameSnapshot>(&raw).ok())
            .unwrap_or_default();
        Self { path, data }
    }

    pub fn snapshot(&self) -> HallOfFameSnapshot {
        self.data.clone()
    }

    /// Records a finished human run and persists atomically if any leaderboard changed.
    pub fn record(&mut self, name: &str, mass: f32, kills: u32, survived_secs: u32) {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            return;
        }
        let rec = ScoreRecord {
            name: clean_name.chars().take(24).collect(),
            mass: mass.round().max(0.0) as u32,
            kills,
            survived_secs,
            recorded_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };

        let mut changed = false;
        changed |= insert_sorted(&mut self.data.top_length, rec.clone(), |a, b| {
            b.mass.cmp(&a.mass).then_with(|| b.kills.cmp(&a.kills))
        });
        if rec.kills > 0 {
            changed |= insert_sorted(&mut self.data.top_kills, rec.clone(), |a, b| {
                b.kills.cmp(&a.kills).then_with(|| b.mass.cmp(&a.mass))
            });
        }
        if rec.survived_secs >= 5 {
            changed |= insert_sorted(&mut self.data.top_survival, rec, |a, b| {
                b.survived_secs
                    .cmp(&a.survived_secs)
                    .then_with(|| b.mass.cmp(&a.mass))
            });
        }

        if changed {
            if let Some(ref p) = self.path {
                if let Err(err) = save_atomic(p, &self.data) {
                    warn!("Could not persist highscores to {}: {err}", p.display());
                }
            }
        }
    }
}

fn insert_sorted<F>(list: &mut Vec<ScoreRecord>, rec: ScoreRecord, cmp: F) -> bool
where
    F: Fn(&ScoreRecord, &ScoreRecord) -> std::cmp::Ordering,
{
    let before = list.clone();
    list.push(rec);
    list.sort_by(cmp);
    list.truncate(MAX_ENTRIES);
    *list != before
}

fn save_atomic(path: &Path, data: &HallOfFameSnapshot) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string_pretty(data)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}
