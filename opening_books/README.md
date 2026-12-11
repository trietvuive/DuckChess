# Opening Books

Opening position books for engine play and SPRT testing, sourced from [Stockfish Books](https://github.com/official-stockfish/books).

Downloaded `*.pgn` and `*.epd` files in this directory are gitignored (use `git add -f` only if you intentionally want to track one).

## Downloading `8moves_v3.pgn`

```bash
curl -fsSL -o /tmp/8moves_v3.pgn.zip \
  https://raw.githubusercontent.com/official-stockfish/books/master/8moves_v3.pgn.zip
unzip -o -d opening_books /tmp/8moves_v3.pgn.zip
```
