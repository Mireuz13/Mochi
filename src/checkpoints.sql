CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sesion TEXT NOT NULL REFERENCES sesiones(id),
    tarea TEXT NOT NULL REFERENCES tareas(id),
    paso INTEGER NOT NULL,
    herramienta TEXT NOT NULL,
    ruta TEXT NOT NULL,
    existia INTEGER NOT NULL,
    contenido BLOB,
    sha256 TEXT,
    fecha INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS checkpoints_por_tarea ON checkpoints(tarea, id DESC);
