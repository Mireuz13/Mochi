CREATE TABLE IF NOT EXISTS criterios (
    tarea TEXT PRIMARY KEY REFERENCES tareas(id),
    datos TEXT NOT NULL
);
