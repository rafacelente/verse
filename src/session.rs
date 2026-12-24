use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::fs::File;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use uuid::Uuid;

use crate::protocol::TurnItem;

const SESSION_VERSION: u32 = 1;

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionLine<T = TurnItem> {
    Session {
        version: u32,
        session: String,
        cwd: String,
    },
    Entry {
        id: u64,
        parent: Option<u64>,
        item: T,
    },
}

pub struct RestoredPath {
    pub history: Vec<TurnItem>,
    pub ids: Vec<u64>,
    pub next_id: u64,
}

pub struct SessionWriter {
    file: File,
}

impl SessionWriter {
    pub async fn create(dir: &Path, cwd: &Path) -> Result<(Self, Uuid)> {
        let id = Uuid::now_v7();
        let path = dir.join(format!("{id}.jsonl"));
        let mut writer = Self::open(&path).await?;
        writer.write_header(id, cwd).await?;
        Ok((writer, id))
    }
    async fn write_header(&mut self, id: Uuid, cwd: &Path) -> Result<()> {
        let header = SessionLine::Session {
            version: SESSION_VERSION,
            session: id.to_string(),
            cwd: cwd.to_string_lossy().into_owned(),
        };
        self.append(&header).await
    }
    pub async fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent).await.with_context(|| {
                format!("failed to create session directory {}", parent.display())
            })?;
        }
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .await
            .with_context(|| format!("failed to open session file {}", path.display()))?;
        Ok(Self { file })
    }

    pub async fn resume(dir: &Path, id: Uuid) -> Result<(Self, RestoredPath)> {
        let path = dir.join(format!("{id}.jsonl"));
        let lines = read_session(&path).await?;
        let restored = active_path(lines)?;
        let file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .with_context(|| format!("failed to open session file {}", path.display()))?;

        Ok((Self { file }, restored))
    }

    pub async fn append(&mut self, line: &SessionLine<&TurnItem>) -> Result<()> {
        let mut json = serde_json::to_string(line)?;
        json.push('\n');
        self.file.write_all(json.as_bytes()).await?;
        self.file.flush().await?;
        Ok(())
    }
}

pub async fn read_session(path: &Path) -> Result<Vec<SessionLine>> {
    let file = File::open(path)
        .await
        .with_context(|| format!("failed to open session file {}", path.display()))?;

    let mut lines = Vec::new();
    let mut buf_lines = BufReader::new(file).lines();
    let mut index = 0;
    while let Some(line) = buf_lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let parsed = serde_json::from_str(&line)
            .with_context(|| format!("invalid session line {}", index + 1))?;
        lines.push(parsed);
        index += 1;
    }
    Ok(lines)
}

pub fn active_path(lines: Vec<SessionLine>) -> Result<RestoredPath> {
    let mut entries: HashMap<u64, (Option<u64>, TurnItem)> = HashMap::new();
    let mut leaf = None;
    let mut next_id = 1;

    let Some(SessionLine::Session { version, .. }) = lines.first() else {
        anyhow::bail!("Couldn't read session: malformed session header.");
    };
    anyhow::ensure!(
        *version == SESSION_VERSION,
        "Unsupported session version: {version}. Migration logic required to be supported under current version {SESSION_VERSION}."
    );

    for line in lines {
        if let SessionLine::Entry { id, parent, item } = line {
            leaf = Some(id);
            next_id = next_id.max(id + 1);
            entries.insert(id, (parent, item));
        }
    }

    let mut current = leaf;
    let mut history: Vec<TurnItem> = Vec::new();
    let mut ids: Vec<u64> = Vec::new();
    while let Some(id) = current {
        let (parent, item) = entries.remove(&id).with_context(|| {
            format!("Cannot restore session. Entry {id} is missing or referenced twice.")
        })?;
        history.push(item);
        ids.push(id);
        current = parent;
    }
    history.reverse();
    ids.reverse();

    Ok(RestoredPath {
        history,
        ids,
        next_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use tempfile::tempdir;

    async fn read_lines(path: &Path) -> Result<Vec<SessionLine>> {
        let content = tokio::fs::read_to_string(path).await?;
        content
            .lines()
            .map(|l| serde_json::from_str(l).map_err(Into::into))
            .collect()
    }

    fn only_file_in(dir: &Path) -> PathBuf {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(entries.len(), 1);
        entries.pop().unwrap()
    }

    #[tokio::test]
    async fn create_writes_header() -> Result<()> {
        let dir = tempdir()?;
        SessionWriter::create(dir.path(), Path::new("/tmp/verse_project/")).await?;

        let path = only_file_in(dir.path());
        assert_eq!(path.extension().unwrap(), "jsonl");

        let lines = read_lines(&path).await?;
        assert_eq!(lines.len(), 1);
        assert!(matches!(
            &lines[0],
            SessionLine::Session { version: 1, cwd, .. } if cwd == "/tmp/verse_project/"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn open_creates_missing_parent_dirs() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("a/b/c/session.jsonl");

        SessionWriter::open(&path).await?;

        assert!(path.exists());
        Ok(())
    }

    #[tokio::test]
    async fn reopening_appends_instead_of_truncating() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("s.jsonl");

        let header = SessionLine::Session {
            version: 1,
            session: "x".into(),
            cwd: "/".into(),
        };
        SessionWriter::open(&path).await?.append(&header).await?;
        SessionWriter::open(&path).await?.append(&header).await?;

        assert_eq!(read_lines(&path).await?.len(), 2);
        Ok(())
    }

    fn header() -> SessionLine {
        SessionLine::Session {
            version: SESSION_VERSION,
            session: "x".into(),
            cwd: "/".into(),
        }
    }

    fn entry(id: u64, parent: Option<u64>, text: &str) -> SessionLine {
        SessionLine::Entry {
            id,
            parent,
            item: TurnItem::User(crate::protocol::UserMessage {
                role: "user".into(),
                content: text.into(),
            }),
        }
    }

    fn texts(history: &[TurnItem]) -> Vec<&str> {
        history
            .iter()
            .map(|item| match item {
                TurnItem::User(message) => message.content.as_str(),
                other => panic!("expected a user message, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn active_path_skips_an_abandoned_branch() -> Result<()> {
        let restored = active_path(vec![
            header(),
            entry(1, None, "a"),
            entry(2, Some(1), "b"),
            entry(3, Some(2), "abandoned"),
            entry(4, Some(2), "c"),
        ])?;
        assert_eq!(texts(&restored.history), vec!["a", "b", "c"]);
        assert_eq!(restored.ids, vec![1, 2, 4]);
        assert_eq!(restored.next_id, 5);
        Ok(())
    }

    #[test]
    fn next_id_counts_abandoned_entries() -> Result<()> {
        // The leaf is entry 2, but id 3 was already used by an abandoned branch.
        let restored = active_path(vec![
            header(),
            entry(1, None, "a"),
            entry(3, Some(1), "abandoned"),
            entry(2, Some(1), "b"),
        ])?;
        assert_eq!(restored.ids, vec![1, 2]);
        assert_eq!(restored.next_id, 4);
        Ok(())
    }

    #[test]
    fn active_path_fails_on_a_missing_parent() {
        let err = active_path(vec![header(), entry(2, Some(1), "b")])
            .err()
            .expect("a missing parent should fail");
        assert_eq!(
            format!("{err:#}"),
            "Cannot restore session. Entry 1 is missing or referenced twice."
        );
    }

    #[test]
    fn active_path_fails_on_a_cycle() {
        let result = active_path(vec![
            header(),
            entry(1, Some(2), "a"),
            entry(2, Some(1), "b"),
        ]);
        assert!(result.is_err());
    }
}
