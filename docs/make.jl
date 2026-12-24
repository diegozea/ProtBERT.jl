using Documenter
using DocumenterCitations
using DocumenterCodeBlocks
import ProtBERT

DocMeta.setdocmeta!(ProtBERT, :DocTestSetup, :(using ProtBERT); recursive = true)

# Local builds also work from an unpacked source tree with no Git remote.
on_github = get(ENV, "GITHUB_ACTIONS", "") == "true" && haskey(ENV, "GITHUB_REPOSITORY")
repo = on_github ? "github.com/" * ENV["GITHUB_REPOSITORY"] : nothing

# Generate both pages before Documenter looks for doctests.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
sections = split(readme, "<!-- end-of-docs -->")
length(sections) == 2 || error("Expected exactly one <!-- end-of-docs --> in README.md")
isempty(strip(first(sections))) && error("The overview in README.md is empty")
# Keep remote badges out of the offline manual and resolve GitHub's lowercase heading ID.
overview = replace(first(sections),
    r"(?s)<!-- badges: start -->.*?<!-- badges: end -->\s*" => "",
    "](docs/src/installation.md#prefetch-for-offline-use)" => "](@ref \"Prefetch for offline use\")")
write(joinpath(@__DIR__, "src", "index.md"), overview, "\n[Developer guide](developer.md)\n")

function guide_link(path)
    path == "README.md" && return "index.md"
    startswith(path, "docs/src/") && return chopprefix(path, "docs/src/")
    ".." in splitpath(path) && error("Expected a package-relative link in CONTRIBUTING.md")
    source = joinpath(@__DIR__, "..", path)
    isfile(source) || error("Missing file linked from CONTRIBUTING.md: $path")
    if on_github
        return "https://$repo/blob/$(ENV["GITHUB_SHA"])/$path"
    end

    # Documenter requires local links to stay inside the build. The .txt suffix
    # lets readers open the source without Documenter treating it as another page.
    asset = "sources/$path.txt"
    target = joinpath(@__DIR__, "src", asset)
    mkpath(dirname(target))
    cp(source, target; force = true)
    return asset
end

# Rewrite only simple package-relative destinations. GitHub lowercases heading IDs.
guide = read(joinpath(@__DIR__, "..", "CONTRIBUTING.md"), String)
guide = replace(guide,
    r"(?<=\]\()[\w.-]+(?:/[\w.-]+)*(?=\))" => guide_link,
    "](#check-the-original-models)" => "](@ref \"Check the original models\")")
write(joinpath(@__DIR__, "src", "developer.md"), guide)

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :numeric)

makedocs(;
    modules = [ProtBERT],
    authors = "Diego Javier Zea and contributors",
    sitename = "ProtBERT.jl",
    remotes = nothing,
    checkdocs = :public,
    doctest = true,
    plugins = [bib, CodeBlocks(; min_lines = 8)],
    format = Documenter.HTML(;
        prettyurls = on_github,
        edit_link = nothing,
        repolink = on_github ? "https://" * repo : nothing,
        inventory_version = string(pkgversion(ProtBERT))
    ),
    pages = [
        "Overview" => "index.md",
        "Installation and weights" => "installation.md",
        "Inference" => "inference.md",
        "Training and fine-tuning" => "training.md",
        "Performance and reproducibility" => "numerics.md",
        "Validation results" => "validation.md",
        "API reference" => "api.md",
        "Developer guide" => "developer.md",
        "Citations and licenses" => "references.md"
    ]
)

if on_github && get(ENV, "DOCUMENTER_DEPLOY", "") == "true" &&
   get(ENV, "GITHUB_EVENT_NAME", "") == "push"
    deploydocs(;
        repo = repo * ".git",
        devbranch = get(ENV, "DOCUMENTER_DEVBRANCH", "main")
    )
end
