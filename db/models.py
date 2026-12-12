from datetime import datetime, timezone

from sqlalchemy import String, Integer, Float, DateTime, Text, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    business_name: Mapped[str] = mapped_column(String(200), default="")
    password_hash: Mapped[str] = mapped_column(String(64))
    salt: Mapped[str] = mapped_column(String(32))
    # Stored as naive UTC (SQLite does not preserve tzinfo across round-trips even
    # with DateTime(timezone=True) — treat all values here as UTC by convention).
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

    businesses: Mapped[list["Business"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Business(Base):
    __tablename__ = "businesses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    name: Mapped[str] = mapped_column(String(200))
    sector: Mapped[str] = mapped_column(String(100))
    url: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text, default="")
    keywords: Mapped[str] = mapped_column(Text, default="")
    queries: Mapped[str] = mapped_column(Text, default="")
    # One "Name, URL" pair per line, raw user input stored as-is (same
    # convention as keywords/queries) — see pipeline.business_repo for the
    # parser. Empty means "no explicit competitors": run_analysis falls back
    # to the curated sector pool in that case.
    custom_competitors: Mapped[str] = mapped_column(Text, default="")
    # Stored as naive UTC (SQLite does not preserve tzinfo across round-trips even
    # with DateTime(timezone=True) — treat all values here as UTC by convention).
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

    user: Mapped["User | None"] = relationship(back_populates="businesses")
    competitors: Mapped[list["Competitor"]] = relationship(
        back_populates="business", cascade="all, delete-orphan"
    )
    runs: Mapped[list["Run"]] = relationship(
        back_populates="business", cascade="all, delete-orphan"
    )


class Competitor(Base):
    __tablename__ = "competitors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"))
    name: Mapped[str] = mapped_column(String(200))
    url: Mapped[str] = mapped_column(String(500))

    business: Mapped["Business"] = relationship(back_populates="competitors")


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"))
    geo_score: Mapped[float] = mapped_column(Float)
    query_count: Mapped[int] = mapped_column(Integer, default=0)
    report_json: Mapped[str] = mapped_column(Text)
    # Stored as naive UTC (SQLite does not preserve tzinfo across round-trips even
    # with DateTime(timezone=True) — treat all values here as UTC by convention).
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

    business: Mapped["Business"] = relationship(back_populates="runs")


class ScrapedPageCache(Base):
    __tablename__ = "scraped_page_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(String(500), unique=True)
    content: Mapped[str] = mapped_column(Text)
    # Stored as naive UTC (SQLite does not preserve tzinfo across round-trips even
    # with DateTime(timezone=True) — treat all values here as UTC by convention).
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class GeminiResponseCache(Base):
    __tablename__ = "gemini_response_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cache_key: Mapped[str] = mapped_column(String(64), unique=True)
    response_text: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
