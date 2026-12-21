"""The shared catalog: one database layout that every agent reads and writes.

There are two databases with this layout, so that private names stay apart:
  index/lab.db               papers and code read by the librarian
  <LAB_DATA>_catalog/lab.db  the lab's own data, outside this project
"""
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import ForeignKey, UniqueConstraint, create_engine, event, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    description: Mapped[str] = mapped_column(default="")


class Subject(Base):
    __tablename__ = "subjects"
    __table_args__ = (UniqueConstraint("project_id", "code"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))
    code: Mapped[str]  # a study code, never a person's name


class ScanSession(Base):
    __tablename__ = "sessions"
    __table_args__ = (UniqueConstraint("subject_id", "modality", "label"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    subject_id: Mapped[int] = mapped_column(ForeignKey("subjects.id"))
    modality: Mapped[str]  # US or MRI
    label: Mapped[str] = mapped_column(default="")
    scan_date: Mapped[date | None]


class File(Base):
    __tablename__ = "files"
    __table_args__ = (UniqueConstraint("root", "path"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    root: Mapped[str]  # "LAB_DATA", or the folder the librarian was given
    path: Mapped[str]  # relative to root, so the data folder can be moved
    top_folder: Mapped[str] = mapped_column(default="")
    extension: Mapped[str] = mapped_column(default="")
    size_bytes: Mapped[int]
    modified_ns: Mapped[int]
    sha256: Mapped[str | None] = mapped_column(index=True)
    format: Mapped[str | None]  # from the content, such as DICOM
    kind: Mapped[str | None]  # what it is for: pdf, code, table, image, label...
    status: Mapped[str]
    mismatch: Mapped[bool] = mapped_column(default=False)  # extension and content disagree
    missing: Mapped[bool] = mapped_column(default=False)  # was here once, is gone now
    chunks: Mapped[int] = mapped_column(default=0)  # pieces in the search index
    checked_at: Mapped[datetime]
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"))
    session_id: Mapped[int | None] = mapped_column(ForeignKey("sessions.id"))


class FileLink(Base):
    """child was derived from parent: a label of a scan, a new version, or a copy."""
    __tablename__ = "file_links"
    __table_args__ = (UniqueConstraint("child_id", "parent_id", "relation"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    child_id: Mapped[int] = mapped_column(ForeignKey("files.id"))
    parent_id: Mapped[int] = mapped_column(ForeignKey("files.id"))
    relation: Mapped[str]  # label_of, version_of, duplicate_of
    evidence: Mapped[str] = mapped_column(default="")
    confirmed: Mapped[bool] = mapped_column(default=False)  # True only after a person agreed


class CodeRepo(Base):
    __tablename__ = "code_repos"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"))
    location: Mapped[str] = mapped_column(unique=True)


class Commit(Base):
    __tablename__ = "commits"
    __table_args__ = (UniqueConstraint("repo_id", "sha"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("code_repos.id"))
    sha: Mapped[str]
    committed_at: Mapped[datetime]
    message: Mapped[str] = mapped_column(default="")


class Run(Base):
    """One experiment: which code, on which files, gave which results."""
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    commit_id: Mapped[int | None] = mapped_column(ForeignKey("commits.id"))
    started_at: Mapped[datetime | None]
    description: Mapped[str] = mapped_column(default="")


class RunFile(Base):
    __tablename__ = "run_files"
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("files.id"), primary_key=True)
    role: Mapped[str] = mapped_column(primary_key=True)  # input or output


@contextmanager
def open_catalog(folder: Path):
    """Open folder/lab.db, creating it if needed. The caller commits."""
    folder.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{folder / 'lab.db'}")

    @event.listens_for(engine, "connect")
    def enforce_links(connection, _):
        connection.execute("PRAGMA foreign_keys = ON")

    try:
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            yield db
    finally:
        engine.dispose()


def save_file(db: Session, root: str, path: str, **values) -> None:
    """Add a file, or update it and keep its id, so links to it stay valid."""
    values |= {"missing": False, "checked_at": datetime.now()}
    statement = insert(File).values(root=root, path=path, **values)
    db.execute(statement.on_conflict_do_update(index_elements=["root", "path"], set_=values))


def sync_projects(db: Session, projects: list[dict]) -> dict[str, int]:
    """Copy projects.yaml into the catalog. Returns data folder -> project id."""
    folders = {}
    for entry in projects:
        project = db.scalar(select(Project).where(Project.name == entry["name"]))
        if project is None:
            project = Project(name=entry["name"])
            db.add(project)
        project.description = entry.get("description") or ""
        db.flush()
        for location in entry.get("repos") or []:
            repo = db.scalar(select(CodeRepo).where(CodeRepo.location == location))
            if repo is None:
                repo = CodeRepo(location=location)
                db.add(repo)
            repo.project_id = project.id
        for folder in entry.get("data_folders") or []:
            folders[folder] = project.id
    return folders
