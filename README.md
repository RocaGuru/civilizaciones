# Civilizaciones · un podcast de MHB

Guiones y audios del podcast **Civilizaciones**, que se escucha en la app Radio Despertador.

- `guiones/`: un `.txt` por episodio. Los números van escritos en letra; el texto entre «comillas latinas» lo lee la segunda voz.
- `episodios.json`: orden y títulos de la serie. Un episodio sin guion sale en la app como «pronto».
- Cada `push` a `main` genera con voz neuronal (Piper: narrador *davefx*, presentadora *sharvard*) solo los episodios nuevos o cambiados, y los publica en la release [`audio`](https://github.com/RocaGuru/civilizaciones/releases/tag/audio) junto con `index.json`, que es la lista que lee la app.
