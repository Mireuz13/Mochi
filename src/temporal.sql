CREATE TABLE hechos_temporales (
    publicacion INTEGER PRIMARY KEY REFERENCES eventos(id),
    clave TEXT NOT NULL,
    asunto TEXT NOT NULL,
    valor TEXT,
    desde INTEGER NOT NULL,
    evidencia INTEGER NOT NULL REFERENCES eventos(id),
    CHECK (evidencia < publicacion)
);
CREATE INDEX hechos_clave_desde ON hechos_temporales(clave,desde,publicacion);
CREATE INDEX hechos_evidencia ON hechos_temporales(evidencia);
CREATE VIRTUAL TABLE hechos_fts USING fts5(
    clave, asunto, content='hechos_temporales', content_rowid='publicacion', tokenize='unicode61'
);
CREATE TRIGGER hechos_fts_insert AFTER INSERT ON hechos_temporales BEGIN
    INSERT INTO hechos_fts(rowid,clave,asunto) VALUES (new.publicacion,new.clave,new.asunto);
END;
