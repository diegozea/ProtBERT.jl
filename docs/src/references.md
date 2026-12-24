# Citations and licenses

## How to cite

Use the software citation in `CITATION.cff` to credit ProtBERT.jl.
Cite Elnaggar and colleagues [elnaggar2022](@cite) when using the pretrained
models. Record the chosen checkpoint and its revision. For numerical
comparisons, also record the result of `ProtBERT.numerical_profile(enc)`.
For the architecture see Devlin and colleagues [devlin2019](@cite).
For the Julia neural network framework see Pal [pal2023](@cite).
The [BibTeX file](refs.bib) includes all three entries.

```@bibliography
```

```@eval
using Markdown
import ProtBERT
Markdown.parse_file(pkgdir(ProtBERT, "THIRD_PARTY_NOTICES.md"))
```

Locate the complete notices, source revisions and file hashes in your
installation with these commands.

```julia
using ProtBERT
println(pkgdir(ProtBERT, "THIRD_PARTY_NOTICES.md"))
println(pkgdir(ProtBERT, "LICENSES", "attribution.toml"))
println(pkgdir(ProtBERT, "data", "checkpoints.toml"))
println(pkgdir(ProtBERT, "data", "README.md"))
```

## Notices for this manual

The manual includes stylesheets and scripts from
[Documenter](https://github.com/JuliaDocs/Documenter.jl),
[DocumenterCitations](https://github.com/JuliaDocs/DocumenterCitations.jl)
and [DocumenterCodeBlocks](https://github.com/fredrikekre/DocumenterCodeBlocks.jl).
The following notices come from the packages used to build these pages.

```@eval
using Markdown
import ProtBERT, Documenter, DocumenterCitations, DocumenterCodeBlocks
notices = map((ProtBERT, Documenter, DocumenterCitations, DocumenterCodeBlocks)) do mod
    file = mod === Documenter ? "LICENSE.md" : "LICENSE"
    string(mod, ".jl ", pkgversion(mod), "\n", read(pkgdir(mod, file), String))
end
Markdown.MD(Markdown.Code("text", join(notices, "\n")))
```
