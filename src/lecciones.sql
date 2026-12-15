CREATE TABLE lecciones (
    id INTEGER PRIMARY KEY,
    perfil TEXT NOT NULL REFERENCES perfiles(id),
    tarea TEXT NOT NULL REFERENCES tareas(id),
    clase TEXT NOT NULL CHECK(clase IN ('herramienta','observacion')),
    clave TEXT NOT NULL,
    herramienta TEXT NOT NULL,
    perfil_herramienta TEXT NOT NULL REFERENCES perfiles(id),
    revision_herramienta INTEGER NOT NULL,
    perfil_observacion TEXT REFERENCES perfiles(id),
    revision_observacion INTEGER,
    fallo INTEGER NOT NULL REFERENCES eventos(id),
    evidencia INTEGER NOT NULL REFERENCES eventos(id),
    cierre INTEGER NOT NULL REFERENCES eventos(id),
    CHECK(fallo<evidencia AND evidencia<cierre),
    CHECK((clase='observacion')=(perfil_observacion IS NOT NULL)),
    CHECK((clase='observacion')=(revision_observacion IS NOT NULL)),
    UNIQUE(tarea,clase,clave)
);
CREATE INDEX lecciones_por_perfil ON lecciones(perfil,cierre DESC);
CREATE INDEX lecciones_por_requisito ON lecciones(clase,clave,perfil,cierre DESC);
CREATE INDEX lecciones_por_tarea ON lecciones(tarea);
