"""
SudStop CMMS – FastAPI + SQLite backend (Option C+)
Adds JWT auth w/ roles, file uploads for ticket attachments, and CSV importer for PM tasks.

Install (new deps):
  pip install fastapi uvicorn[standard] sqlalchemy pydantic-settings python-multipart passlib[bcrypt] PyJWT aiofiles

Run:
  uvicorn app_jwt:app --reload --port 8000

ENV:
  API_KEY   (optional: legacy header auth still accepted)
  JWT_SECRET (default: "devsecret")
  JWT_ALG    (default: "HS256")
  DB_URL     (default: sqlite:///./sudstop.db)
  UPLOAD_DIR (default: ./uploads)

Notes:
- Seeds 1 admin user (email admin@sudstop.local / password: sudstop).
- JWT token returned from /auth/login; use Authorization: Bearer <token> on requests.
- Role-guard example: @requires_role(["Admin","DM"]).
"""
from __future__ import annotations

from datetime import datetime, timedelta, date
from typing import List, Optional
from contextlib import asynccontextmanager
import os, csv, io

from fastapi import FastAPI, Depends, HTTPException, status, Header, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from sqlalchemy import (
    create_engine, Column, Integer, String, Date, ForeignKey, Float, Text
)
from sqlalchemy.orm import sessionmaker, declarative_base, relationship, Session
from passlib.context import CryptContext
import jwt

# ---------------------------
# Settings
# ---------------------------
class Settings(BaseSettings):
    API_KEY: str = "devkey"  # legacy fallback
    DB_URL: str = "sqlite:///./sudstop.db"
    JWT_SECRET: str = "devsecret"
    JWT_ALG: str = "HS256"
    UPLOAD_DIR: str = "./uploads"
    CORS: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173"

settings = Settings()

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ---------------------------
# DB setup
# ---------------------------
engine = create_engine(settings.DB_URL, connect_args={"check_same_thread": False} if settings.DB_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()

# ---------------------------
# ORM Models
# ---------------------------
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)  # Admin / DM / GM / Tech
    email = Column(String, unique=True)
    password_hash = Column(String, nullable=True)

class Site(Base):
    __tablename__ = "sites"
    id = Column(Integer, primary_key=True)
    code = Column(String, unique=True, index=True)
    name = Column(String, nullable=False)
    district = Column(String, nullable=True)
    status = Column(String, default="Open")

class Vendor(Base):
    __tablename__ = "vendors"
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)

class Ticket(Base):
    __tablename__ = "tickets"
    id = Column(Integer, primary_key=True)
    title = Column(String, nullable=False)
    site_id = Column(Integer, ForeignKey("sites.id"), index=True, nullable=False)
    priority = Column(String, default="Medium")
    status = Column(String, default="Open")
    system = Column(String, default="Electrical")
    created_at = Column(Date, default=date.today)
    due_date = Column(Date, nullable=True)
    assignee_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=True)
    cost = Column(Float, default=0)
    notes = Column(Text, default="")

    site = relationship("Site")
    assignee = relationship("User")
    vendor = relationship("Vendor")
    attachments = relationship("Attachment", cascade="all, delete-orphan")

class Attachment(Base):
    __tablename__ = "attachments"
    id = Column(Integer, primary_key=True)
    ticket_id = Column(Integer, ForeignKey("tickets.id"), index=True)
    filename = Column(String, nullable=False)
    content_type = Column(String, nullable=True)
    path = Column(String, nullable=False)
    uploaded_on = Column(Date, default=date.today)

class PMTask(Base):
    __tablename__ = "pm_tasks"
    id = Column(Integer, primary_key=True)
    site_id = Column(Integer, ForeignKey("sites.id"))
    title = Column(String, nullable=False)
    frequency = Column(String)  # Weekly/Monthly/Semi-Annual
    completed_on = Column(Date, nullable=True)

    site = relationship("Site")

# ---------------------------
# Schemas
# ---------------------------
class SiteIn(BaseModel):
    code: str
    name: str
    district: Optional[str] = None
    status: Optional[str] = "Open"

class SiteOut(SiteIn):
    id: int
    class Config:
        orm_mode = True

class TicketIn(BaseModel):
    title: str
    site_id: int
    priority: str = "Medium"
    status: str = "Open"
    system: str = "Electrical"
    due_date: Optional[date] = None
    assignee_id: Optional[int] = None
    vendor_id: Optional[int] = None
    cost: float = 0
    notes: str = ""

class TicketPatch(BaseModel):
    id: int
    title: Optional[str] = None
    site_id: Optional[int] = None
    priority: Optional[str] = None
    status: Optional[str] = None
    system: Optional[str] = None
    due_date: Optional[date] = None
    assignee_id: Optional[int] = None
    vendor_id: Optional[int] = None
    cost: Optional[float] = None
    notes: Optional[str] = None

class TicketOut(TicketIn):
    id: int
    created_at: date
    class Config:
        orm_mode = True

class VendorOut(BaseModel):
    id: int
    name: str
    class Config:
        orm_mode = True

class PMMetricOut(BaseModel):
    week: str
    compliance: int

class SpendMetricOut(BaseModel):
    week: str
    spend: float

class LoginIn(BaseModel):
    email: str
    password: str

class LoginOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    name: str

# ---------------------------
# Auth helpers
# ---------------------------

def jwt_encode(payload: dict) -> str:
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALG)

def jwt_decode(token: str) -> dict:
    try:
        return jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALG])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

async def require_api_key(x_api_key: str = Header(default="")):
    if settings.API_KEY and x_api_key == settings.API_KEY:
        return True
    # if header missing or wrong, we don't fail yet — JWT may be provided
    return False

async def get_current_user(
    db: Session = Depends(lambda: SessionLocal()),
    auth: str = Header(default="", alias="Authorization"),
    _: bool = Depends(require_api_key),
):
    # Allow either API key (legacy) or JWT in Authorization header
    if auth.startswith("Bearer "):
        token = auth.split(" ", 1)[1]
        data = jwt_decode(token)
        user = db.query(User).get(int(data.get("sub")))
        if not user:
            raise HTTPException(401, "User not found")
        return user
    # Legacy API-key-only access: return a synthetic Admin
    if _:
        user = db.query(User).filter(User.role=="Admin").first()
        if user:
            return user
    raise HTTPException(401, "Not authenticated")

def requires_role(roles: List[str]):
    def dep(user: User = Depends(get_current_user)):
        if user.role not in roles:
            raise HTTPException(403, detail="Forbidden")
        return user
    return dep

# ---------------------------
# App + seed
# ---------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    db = SessionLocal()
    try:
        if not db.query(Site).first():
            db.add_all([
                Site(code="6051", name="Sud Stop – Mount Dora, FL", district="S", status="Open"),
                Site(code="6052", name="Sud Stop – Daytona, FL", district="S", status="Open"),
                Site(code="6053", name="Sud Stop – DeFuniak Springs, FL", district="S", status="Open"),
                Site(code="6054", name="Sud Stop – Norcross, GA", district="NE", status="Open"),
                Site(code="6165", name="Sud Stop – Riverview, FL (Dev)", district="S", status="Development"),
                Site(code="6169", name="Sud Stop – Athens, AL (Dev)", district="NE", status="Development"),
            ])
        if not db.query(User).first():
            db.add_all([
                User(name="Admin", role="Admin", email="admin@sudstop.local", password_hash=pwd_ctx.hash("sudstop")),
                User(name="Juan Garcia", role="Tech", email="juan@example.com", password_hash=pwd_ctx.hash("sudstop")),
                User(name="Simon H", role="DM", email="simon@example.com", password_hash=pwd_ctx.hash("sudstop")),
                User(name="Mario", role="DM", email="mario@example.com", password_hash=pwd_ctx.hash("sudstop")),
                User(name="John Finnel", role="DM", email="john@example.com", password_hash=pwd_ctx.hash("sudstop")),
            ])
        if not db.query(Vendor).first():
            db.add_all([
                Vendor(name="Charlie Campbell Electric"),
                Vendor(name="BlueWater Hydraulics"),
                Vendor(name="FoamChem Supply"),
            ])
        db.commit()
        yield
    finally:
        db.close()

app = FastAPI(title="SudStop CMMS API (Option C+)", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.CORS.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]) 

# ---------------------------
# Auth routes
# ---------------------------
@app.post("/auth/login", response_model=LoginOut)
async def login(payload: LoginIn, db: Session = Depends(lambda: SessionLocal())):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not pwd_ctx.verify(payload.password, user.password_hash or ""):
        raise HTTPException(401, "Invalid credentials")
    token = jwt_encode({
        "sub": str(user.id),
        "role": user.role,
        "exp": datetime.utcnow() + timedelta(hours=8),
    })
    return LoginOut(access_token=token, role=user.role, name=user.name)

@app.get("/auth/validate")
async def auth_validate(user: User = Depends(get_current_user)):
    return {"ok": True, "user": {"id": user.id, "name": user.name, "role": user.role}}

# ---------------------------
# Sites & Vendors
# ---------------------------
@app.get("/sites", response_model=List[SiteOut])
async def list_sites(user: User = Depends(get_current_user), db: Session = Depends(lambda: SessionLocal())):
    return db.query(Site).order_by(Site.code).all()

@app.post("/sites", response_model=SiteOut)
async def create_site(payload: SiteIn, user: User = Depends(requires_role(["Admin","DM"])), db: Session = Depends(lambda: SessionLocal())):
    if db.query(Site).filter(Site.code == payload.code).first():
        raise HTTPException(400, detail="Site code already exists")
    site = Site(**payload.dict())
    db.add(site)
    db.commit()
    db.refresh(site)
    return site

@app.patch("/sites/{site_id}", response_model=SiteOut)
async def update_site(site_id: int, payload: SiteIn, user: User = Depends(requires_role(["Admin","DM"])), db: Session = Depends(lambda: SessionLocal())):
    site = db.query(Site).get(site_id)
    if not site:
        raise HTTPException(404, detail="Not found")
    for k, v in payload.dict().items():
        setattr(site, k, v)
    db.commit()
    db.refresh(site)
    return site

@app.get("/vendors", response_model=List[VendorOut])
async def list_vendors(user: User = Depends(get_current_user), db: Session = Depends(lambda: SessionLocal())):
    return db.query(Vendor).order_by(Vendor.name).all()

# ---------------------------
# Tickets
# ---------------------------
@app.get("/tickets", response_model=List[TicketOut])
async def list_tickets(
    user: User = Depends(get_current_user),
    db: Session = Depends(lambda: SessionLocal()),
    q: Optional[str] = Query(default=None),
    status_: Optional[str] = Query(default=None, alias="status"),
    priority: Optional[str] = Query(default=None),
    system: Optional[str] = Query(default=None),
    site_id: Optional[int] = Query(default=None),
):
    qry = db.query(Ticket)
    if q:
        like = f"%{q}%"
        from sqlalchemy import or_
        qry = qry.filter(or_(Ticket.title.ilike(like), Ticket.notes.ilike(like)))
    if status_:
        qry = qry.filter(Ticket.status == status_)
    if priority:
        qry = qry.filter(Ticket.priority == priority)
    if system:
        qry = qry.filter(Ticket.system == system)
    if site_id:
        qry = qry.filter(Ticket.site_id == site_id)
    return qry.order_by(Ticket.created_at.desc()).all()

@app.post("/tickets", response_model=TicketOut)
async def create_ticket(payload: TicketIn, user: User = Depends(requires_role(["Admin","DM","GM","Tech"])), db: Session = Depends(lambda: SessionLocal())):
    t = Ticket(**payload.dict())
    db.add(t)
    db.commit()
    db.refresh(t)
    return t

@app.patch("/tickets/{ticket_id}", response_model=TicketOut)
async def patch_ticket(ticket_id: int, payload: TicketPatch, user: User = Depends(requires_role(["Admin","DM","GM","Tech"])), db: Session = Depends(lambda: SessionLocal())):
    t = db.query(Ticket).get(ticket_id)
    if not t:
        raise HTTPException(404, detail="Not found")
    data = payload.dict(exclude_unset=True)
    data.pop("id", None)
    for k, v in data.items():
        setattr(t, k, v)
    db.commit()
    db.refresh(t)
    return t

@app.delete("/tickets/{ticket_id}")
async def delete_ticket(ticket_id: int, user: User = Depends(requires_role(["Admin","DM"])), db: Session = Depends(lambda: SessionLocal())):
    t = db.query(Ticket).get(ticket_id)
    if not t:
        raise HTTPException(404, detail="Not found")
    db.delete(t)
    db.commit()
    return {"ok": True}

# ---------------------------
# Attachments (uploads)
# ---------------------------
@app.post("/tickets/{ticket_id}/attachments")
async def upload_attachment(ticket_id: int, file: UploadFile = File(...), user: User = Depends(requires_role(["Admin","DM","GM","Tech"])), db: Session = Depends(lambda: SessionLocal())):
    t = db.query(Ticket).get(ticket_id)
    if not t: raise HTTPException(404, "Ticket not found")
    safe_name = f"t{ticket_id}_{int(datetime.utcnow().timestamp())}_{file.filename}"
    dest = os.path.join(settings.UPLOAD_DIR, safe_name)
    # Write file
    import aiofiles
    async with aiofiles.open(dest, 'wb') as out:
        while chunk := await file.read(1024 * 1024):
            await out.write(chunk)
    att = Attachment(ticket_id=ticket_id, filename=file.filename, content_type=file.content_type, path=dest)
    db.add(att); db.commit(); db.refresh(att)
    return {"id": att.id, "filename": att.filename, "content_type": att.content_type}

@app.get("/tickets/{ticket_id}/attachments")
async def list_attachments(ticket_id: int, user: User = Depends(get_current_user), db: Session = Depends(lambda: SessionLocal())):
    t = db.query(Ticket).get(ticket_id)
    if not t: raise HTTPException(404, "Ticket not found")
    rows = db.query(Attachment).filter(Attachment.ticket_id==ticket_id).all()
    return [{"id": r.id, "filename": r.filename, "content_type": r.content_type} for r in rows]

@app.get("/attachments/{attachment_id}")
async def download_attachment(attachment_id: int, user: User = Depends(get_current_user), db: Session = Depends(lambda: SessionLocal())):
    r = db.query(Attachment).get(attachment_id)
    if not r: raise HTTPException(404, "Not found")
    return FileResponse(r.path, media_type=r.content_type or 'application/octet-stream', filename=r.filename)

# ---------------------------
# Metrics & PM Import
# ---------------------------
@app.get("/metrics/pm", response_model=List[PMMetricOut])
async def pm_metrics(user: User = Depends(get_current_user), db: Session = Depends(lambda: SessionLocal())):
    # Simple derived metric: percent of PMTasks completed in trailing 8 weeks (mock if empty)
    from collections import defaultdict
    weeks = []
    today = date.today()
    for i in range(7, -1, -1):
        wk_start = today - timedelta(days=today.weekday()) - timedelta(weeks=i)
        key = wk_start.strftime("%b %d")
        weeks.append(key)
    # naive compliance calc: tasks with completed_on in that week / tasks scheduled (not tracked) -> fallback 90-96
    rows = db.query(PMTask).all()
    if not rows:
        base = [81,86,89,92,90,94,96,95]
        return [{"week": w, "compliance": base[idx % len(base)]} for idx, w in enumerate(weeks)]
    # If you want real compliance, store schedule counts per week; here we approximate: completed tasks count scaled to 100 cap.
    from collections import Counter
    c = Counter((r.completed_on or today).strftime("%b %d") for r in rows)
    return [{"week": w, "compliance": min(100, 80 + c.get(w,0))} for w in weeks]

@app.get("/metrics/vendor-spend", response_model=List[SpendMetricOut])
async def vendor_spend(user: User = Depends(get_current_user)):
    return [
        {"week": "Aug 25", "spend": 1200},
        {"week": "Sep 1", "spend": 980},
        {"week": "Sep 8", "spend": 1650},
        {"week": "Sep 15", "spend": 2100},
        {"week": "Sep 22", "spend": 900},
        {"week": "Sep 29", "spend": 1450},
        {"week": "Oct 6", "spend": 800},
        {"week": "Oct 13", "spend": 1100},
    ]

@app.post("/import/pm")
async def import_pm(
    frequency: str = Form(..., description="Weekly | Monthly | Semi-Annual"),
    file: UploadFile = File(...),
    user: User = Depends(requires_role(["Admin","DM"])),
    db: Session = Depends(lambda: SessionLocal()),
):
    if frequency not in {"Weekly","Monthly","Semi-Annual"}:
        raise HTTPException(400, "Invalid frequency")
    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    reader = csv.DictReader(io.StringIO(text))
    # expected columns: site_code, title, completed_on(YYYY-MM-DD)
    added = 0
    site_map = {s.code: s.id for s in db.query(Site).all()}
    for row in reader:
        code = str(row.get("site_code",""))
        site_id = site_map.get(code)
        if not site_id:
            continue
        title = row.get("title") or f"PM Task {frequency}"
        completed_on = row.get("completed_on")
        dt = None
        if completed_on:
            try:
                dt = date.fromisoformat(completed_on)
            except ValueError:
                dt = None
        db.add(PMTask(site_id=site_id, title=title, frequency=frequency, completed_on=dt))
        added += 1
    db.commit()
    return {"ok": True, "added": added}

# ---------------------------
# Health
# ---------------------------
@app.get("/health")
async def health():
    return {"ok": True, "service": "SudStop CMMS API (Option C+)", "auth": "JWT+API-Key"}

# ---------------------------
# Example curl
# ---------------------------
"""
# Login (JWT)
# curl -s -X POST http://localhost:8000/auth/login -H 'Content-Type: application/json' -d '{"email":"admin@sudstop.local","password":"sudstop"}'
# export TOK=...  # set token from above
# curl -H "Authorization: Bearer $TOK" http://localhost:8000/sites
# Upload attachment
# curl -H "Authorization: Bearer $TOK" -F file=@photo.jpg http://localhost:8000/tickets/1/attachments
# Import PM
# curl -H "Authorization: Bearer $TOK" -F frequency=Weekly -F file=@pm.csv http://localhost:8000/import/pm
"""
