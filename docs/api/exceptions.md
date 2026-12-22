# Exceptions

Every error raised by the package derives from
[`MeshaxError`][meshax.MeshaxError] *and* from the closest
standard-library exception.

```mermaid
graph TD
    E[Exception] --> M[MeshaxError]
    V[ValueError] --> VE[ValidationError]
    M --> VE
    VE --> ES[EmptySeriesError]
    R[RuntimeError] --> NF[NotFittedError]
    M --> NF
```

::: meshax.exceptions
