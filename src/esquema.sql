CREATE TABLE IF NOT EXISTS perfiles (
    id TEXT PRIMARY KEY, padre TEXT REFERENCES perfiles(id), datos TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sesiones (
    id TEXT PRIMARY KEY,
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    padre TEXT REFERENCES sesiones(id),
    hasta INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tareas (
    id TEXT PRIMARY KEY,
    sesion TEXT NOT NULL REFERENCES sesiones(id),
    objetivo TEXT NOT NULL,
    estado TEXT NOT NULL CHECK (estado IN ('en_cola','activa','pausada','completa','fallida','cancelada')),
    paso INTEGER NOT NULL DEFAULT 0,
    max_pasos INTEGER NOT NULL,
    reintentos INTEGER NOT NULL DEFAULT 0,
    max_reintentos INTEGER NOT NULL,
    disponible INTEGER NOT NULL,
    limite INTEGER NOT NULL,
    lease INTEGER,
    dueno TEXT,
    pendiente TEXT,
    efecto INTEGER NOT NULL DEFAULT 0,
    resultado TEXT,
    origen TEXT REFERENCES tareas(id)
);
CREATE INDEX IF NOT EXISTS tareas_origen ON tareas(origen);
CREATE INDEX IF NOT EXISTS tareas_cola ON tareas(estado, disponible, limite);
CREATE UNIQUE INDEX IF NOT EXISTS tarea_activa_por_sesion ON tareas(sesion) WHERE estado='activa';
CREATE TABLE IF NOT EXISTS eventos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sesion TEXT NOT NULL REFERENCES sesiones(id),
    tarea TEXT NOT NULL REFERENCES tareas(id),
    tipo TEXT NOT NULL,
    contenido TEXT NOT NULL,
    fecha INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS eventos_por_sesion ON eventos(sesion,id DESC);
CREATE INDEX IF NOT EXISTS eventos_por_tarea ON eventos(tarea,id DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS eventos_fts USING fts5(contenido, content='eventos', content_rowid='id', tokenize='unicode61');
CREATE TRIGGER IF NOT EXISTS eventos_insert AFTER INSERT ON eventos BEGIN
    INSERT INTO eventos_fts(rowid, contenido) VALUES (new.id,new.contenido);
END;
CREATE TABLE IF NOT EXISTS recursos (
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    tipo TEXT NOT NULL,
    clave TEXT NOT NULL,
    revision INTEGER NOT NULL,
    cuerpo TEXT,
    descripcion TEXT NOT NULL,
    PRIMARY KEY (perfil,tipo,clave,revision)
);
CREATE TABLE IF NOT EXISTS ejemplos (
    id TEXT PRIMARY KEY,
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    tarea TEXT NOT NULL REFERENCES tareas(id),
    entrada TEXT NOT NULL,
    respuesta TEXT NOT NULL,
    UNIQUE (perfil,entrada)
);
CREATE TABLE IF NOT EXISTS promociones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    base TEXT NOT NULL,
    candidata TEXT NOT NULL,
    evidencia TEXT NOT NULL,
    revertida INTEGER NOT NULL DEFAULT 0,
    fecha INTEGER NOT NULL
);
