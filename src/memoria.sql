CREATE TABLE memoria_vectores (
    evento INTEGER NOT NULL REFERENCES eventos(id) ON DELETE CASCADE,
    modelo TEXT NOT NULL,
    comienzo INTEGER NOT NULL CHECK(comienzo >= 0),
    fin INTEGER NOT NULL CHECK(fin > comienzo),
    vector BLOB NOT NULL,
    PRIMARY KEY (evento, modelo, comienzo)
) WITHOUT ROWID;
