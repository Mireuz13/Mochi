CREATE TABLE memoria_compacta (
    evento INTEGER NOT NULL,
    modelo TEXT NOT NULL,
    comienzo INTEGER NOT NULL,
    sesion TEXT NOT NULL REFERENCES sesiones(id),
    objetivo TEXT,
    escala REAL NOT NULL,
    norma REAL NOT NULL,
    error REAL NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (sesion, modelo, evento, comienzo),
    UNIQUE (evento, modelo, comienzo),
    FOREIGN KEY (evento,modelo,comienzo) REFERENCES memoria_vectores(evento,modelo,comienzo) ON DELETE CASCADE
) WITHOUT ROWID;

CREATE TABLE memoria_pendiente (
    evento INTEGER NOT NULL,
    modelo TEXT NOT NULL,
    comienzo INTEGER NOT NULL,
    sesion TEXT NOT NULL REFERENCES sesiones(id),
    PRIMARY KEY (modelo, sesion, evento, comienzo),
    UNIQUE (evento, modelo, comienzo),
    FOREIGN KEY (evento,modelo,comienzo) REFERENCES memoria_vectores(evento,modelo,comienzo) ON DELETE CASCADE
) WITHOUT ROWID;
INSERT INTO memoria_pendiente(evento,modelo,comienzo,sesion)
SELECT m.evento,m.modelo,m.comienzo,e.sesion FROM memoria_vectores m JOIN eventos e ON e.id=m.evento;

CREATE TRIGGER memoria_vector_pendiente AFTER INSERT ON memoria_vectores BEGIN
    INSERT INTO memoria_pendiente(evento,modelo,comienzo,sesion)
    SELECT new.evento,new.modelo,new.comienzo,e.sesion FROM eventos e WHERE e.id=new.evento;
END;
CREATE TRIGGER memoria_vector_compactado AFTER INSERT ON memoria_compacta BEGIN
    DELETE FROM memoria_pendiente WHERE evento=new.evento AND modelo=new.modelo AND comienzo=new.comienzo;
END;
CREATE TRIGGER memoria_compacta_retirada AFTER DELETE ON memoria_compacta
WHEN EXISTS(SELECT 1 FROM memoria_vectores WHERE evento=old.evento AND modelo=old.modelo AND comienzo=old.comienzo)
BEGIN
    INSERT OR IGNORE INTO memoria_pendiente(evento,modelo,comienzo,sesion)
    VALUES(old.evento,old.modelo,old.comienzo,old.sesion);
END;
CREATE TRIGGER memoria_vector_actualizado AFTER UPDATE OF vector,fin ON memoria_vectores BEGIN
    DELETE FROM memoria_compacta WHERE evento=new.evento AND modelo=new.modelo AND comienzo=new.comienzo;
    INSERT OR IGNORE INTO memoria_pendiente(evento,modelo,comienzo,sesion)
    SELECT new.evento,new.modelo,new.comienzo,e.sesion FROM eventos e WHERE e.id=new.evento;
END;
