# Changelog

## 0.2.0

- Classes in the top dimension can now die (the complex is one dimension larger).
- Sparse boundary matrix; oversized input is an error instead of exhausting memory.
- `analyze` and the complex builders return `Result`: empty, mismatched or
  non-finite input is an error.
- Saved barcodes load again (infinite deaths).
- The claim to tell signal from noise is removed.
