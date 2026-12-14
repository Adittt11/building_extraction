import hashlib
import io
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from flask import Blueprint, Response, abort

api = Blueprint('history', __name__)
path = os.getenv('VISION_DB', str(Path(__file__).with_name('vision.sqlite3')))
with closing(sqlite3.connect(path)) as db:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS images(hash TEXT PRIMARY KEY, png BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS runs(
      id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
      name TEXT, model TEXT, width INTEGER, height INTEGER,
      coverage REAL, seconds REAL, source TEXT REFERENCES images(hash), mask BLOB);
    """)


    if 'reference' not in {r[1] for r in db.execute('PRAGMA table_info(runs)')}:
        db.execute('ALTER TABLE runs ADD COLUMN reference TEXT')


def record(name, model, rgb, mask, coverage, seconds, reference):
    buf = io.BytesIO()
    rgb.info.clear()
    rgb.save(buf, format='PNG', compress_level=2)
    data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    with closing(sqlite3.connect(path, timeout=20)) as db, db:
        db.execute('INSERT OR IGNORE INTO images VALUES (?,?)', (digest, data))
        return db.execute('''INSERT INTO runs
            (name, model, width, height, coverage, seconds, source, mask, reference)
            VALUES (?,?,?,?,?,?,?,?,?)''', (name, model, *rgb.size, coverage,
                                         seconds, digest, mask, reference)).lastrowid


@api.get('/api/history')
def history():
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute('''SELECT id,created,name,model,
            width,height,coverage,seconds,reference FROM runs ORDER BY id DESC''')]


@api.get('/api/history/<int:run>/<kind>')
def image(run, kind):
    if kind not in ('image','mask'):
        abort(404)
    query = ('SELECT mask FROM runs WHERE id=?' if kind == 'mask' else
             'SELECT png FROM images JOIN runs ON images.hash=runs.source WHERE runs.id=?')
    with closing(sqlite3.connect(path)) as db:
        row = db.execute(query, (run,)).fetchone()
    if not row:
        abort(404)
    return Response(row[0], mimetype='image/png', headers={'Cache-Control':'private, no-store'})
