# Relatório final — ELE0604

`relatorio.tex` é a fonte do [`relatorio_final.pdf`](../relatorio_final.pdf) (19 páginas).

## Compilar

```bash
xelatex relatorio.tex
xelatex relatorio.tex   # segunda passada, para o sumário
```

Precisa de **xelatex** (não funciona com pdflatex, por causa do `fontspec`) e das
fontes DejaVu. No Ubuntu:

```bash
sudo apt install texlive-xetex texlive-latex-extra fonts-dejavu
```

As figuras ficam em `figuras/` e são geradas pelo notebook da EDA (fig01 a fig07,
repositório [ELE0604-redes-neurais-EDA](https://github.com/leonardolima013/ELE0604-redes-neurais-EDA))
e pelos scripts da raiz deste repositório (fig08 a fig13).

## Observação sobre hifenização

Esta instalação do TeX Live não traz os padrões de hifenização do português.
O documento carrega os do inglês na linha logo após `\begin{document}`, o que
evita linhas transbordando a margem. Se você tiver `texlive-lang-portuguese`
instalado, pode apagar essa linha e a hifenização fica correta.
