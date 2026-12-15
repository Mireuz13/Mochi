CREATE TABLE IF NOT EXISTS evaluaciones_gguf (
    id TEXT PRIMARY KEY,
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    identidad TEXT NOT NULL,
    creada INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS mediciones_gguf (
    evaluacion TEXT NOT NULL REFERENCES evaluaciones_gguf(id) ON DELETE CASCADE,
    caso TEXT NOT NULL,
    rol TEXT NOT NULL CHECK(rol IN ('base','candidata')),
    acierto INTEGER NOT NULL CHECK(acierto IN (0,1)),
    huella_respuesta TEXT NOT NULL,
    PRIMARY KEY(evaluacion,caso,rol)
) WITHOUT ROWID;
