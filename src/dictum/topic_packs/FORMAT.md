# Subject pack format

One file per subject, `<slug>.txt`, read by `topics.py`.

```
name: computer science
terms:
Kubernetes; PostgreSQL; idempotent; memoization
mutex; semaphore; Dijkstra's algorithm
common:
compile runtime server query thread
```

- `name:` is how the fixing model reads the subject, lowercase.
- `terms:` jargon, written exactly as it should appear in text, separated by `;` or newlines.
- `common:` everyday single words the subject uses, lowercase, separated by spaces. They only
  help decide that a screen is about the subject.
- A line starting with `#` is a comment.
