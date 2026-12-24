# Run the same Julia definitions readers see in the manual on real checkpoints.
# Markdown handles the fences. Only named script doctests contain shared code.
import Markdown
import ProtBERT

function include_doctest(page, name)
    path = pkgdir(ProtBERT, "docs", "src", "$page.md")
    blocks = Markdown.parse_file(path).content
    marker = r"^# output$"m
    scripts = filter(blocks) do block
        block isa Markdown.Code && occursin(marker, block.code) &&
            strip(first(split(block.language, ';'))) == "jldoctest $name"
    end
    code, _ = split(only(scripts).code, marker; limit = 2)
    return Base.include_string(@__MODULE__, code, path)
end
