import Aqua, ExplicitImports

@testset "Package quality" begin
    Aqua.test_all(ProtBERT; undocumented_names = true)
    ExplicitImports.test_explicit_imports(ProtBERT; all_qualified_accesses_are_public = false)

    # Julia 1.11 introduced public names. Some qualified library calls lack
    # public metadata. Review their owners and retest them on dependency updates.
    if VERSION >= v"1.11"
        report = ExplicitImports.check_all_qualified_accesses_are_public(ProtBERT; throw = false)
        reviewed = readlines(joinpath(@__DIR__, "qualified_accesses.txt"))
        current = isnothing(report) ? String[] :
                  ["$(item.accessing_from).$(item.name)" for item in report.bad_imports]
        @test isempty(setdiff(current, reviewed))
    end
end
