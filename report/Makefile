# Build the IEEE report. Run "make help" for the available commands.

MAIN      := main
MAX_PAGES := 4
FIGURES   := $(wildcard ../outputs/figures/*.png)
LATEX     := pdflatex -interaction=nonstopmode -halt-on-error -file-line-error

.DEFAULT_GOAL := pdf
.DELETE_ON_ERROR:
.PHONY: pdf check todo view clean distclean help

pdf: $(MAIN).pdf            ## Compile the report (default)

# LaTeX runs several times so that citations and references resolve.
$(MAIN).pdf: $(MAIN).tex references.bib $(FIGURES)
	$(LATEX) $(MAIN)
	bibtex $(MAIN)
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

check: pdf                  ## Check page limit and undefined references
	@pages=$$(pdfinfo $(MAIN).pdf | awk '/^Pages:/ {print $$2}'); \
	echo "Pages: $$pages (limit $(MAX_PAGES))"; \
	test "$$pages" -le $(MAX_PAGES)
	@if grep -i "undefined" $(MAIN).log; then exit 1; else echo "References: OK"; fi

todo:                       ## List the remaining TODO placeholders
	@grep -n '\\todo{' $(MAIN).tex | grep -v newcommand || echo "No TODOs left"

view: pdf                   ## Compile and open the PDF
	xdg-open $(MAIN).pdf

clean:                      ## Delete temporary files, keep the PDF
	$(RM) $(addprefix $(MAIN).,aux bbl blg log out toc lof lot fls fdb_latexmk synctex.gz)

distclean: clean            ## Delete temporary files and the PDF
	$(RM) $(MAIN).pdf

help:                       ## Show this list
	@awk -F ':.*## ' '/^[a-z]+:.*## / {split($$1, t, ":"); printf "  make %-10s %s\n", t[1], $$2}' $(MAKEFILE_LIST)
