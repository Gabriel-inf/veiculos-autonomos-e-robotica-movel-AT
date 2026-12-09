"""Gera relatorio.html, ex4b_arquitetura_L4.html e ex1b.html para abrir no navegador (com as imagens).

O .md aberto num editor de texto comum não mostra as figuras. Os HTML usam os MESMOS arquivos de outputs/ por
caminho relativo, então devem ficar na pasta do AT (é só abrir com duplo clique depois de extrair o ZIP).
Uso: python gerar_relatorio_html.py
"""
import os
import re
import subprocess
import sys

import mistune

ROOT = os.path.dirname(os.path.abspath(__file__))
CSS = """
body { font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif; max-width: 1150px; margin: 2em auto;
       padding: 0 1.5em; line-height: 1.55; color: #1f2328; }
h1 { border-bottom: 2px solid #d0d7de; padding-bottom: .3em; }
h2 { border-bottom: 1px solid #d0d7de; padding-bottom: .25em; margin-top: 2em; }
table { border-collapse: collapse; margin: 1em 0; font-size: .92em; display: block; overflow-x: auto; }
th, td { border: 1px solid #d0d7de; padding: 5px 9px; }
th { background: #f6f8fa; }
tr:nth-child(even) td { background: #fafbfc; }
img { max-width: 100%; border: 1px solid #e5e7eb; margin: .6em 0; }
code { background: #f3f4f6; padding: .1em .35em; border-radius: 4px; font-size: .9em; }
pre { background: #f6f8fa; padding: 1em; overflow-x: auto; border-radius: 6px; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #d0d7de; margin: 0; padding-left: 1em; color: #57606a; }
"""


def md_para_html(md_path, html_path):
    md = open(md_path, encoding="utf-8").read()
    corpo = mistune.create_markdown(plugins=["table", "strikethrough", "url"], escape=False)(md)
    # links entre documentos apontam para as versões HTML
    corpo = re.sub(r'href="([^"#]+)\.md"', r'href="\1.html"', corpo)
    corpo = corpo.replace('href="ex1b.ipynb"', 'href="ex1b.html"')
    titulo = re.search(r"^# (.+)$", md, re.M)
    titulo = titulo.group(1) if titulo else os.path.basename(md_path)
    html = (f'<!DOCTYPE html>\n<html lang="pt-BR"><head><meta charset="utf-8"><title>{titulo}</title>'
            f"<style>{CSS}</style></head><body>\n{corpo}\n</body></html>\n")
    open(html_path, "w", encoding="utf-8").write(html)
    print(f"{os.path.basename(html_path)}: {len(html) / 1e3:.0f} kB")


if __name__ == "__main__":
    os.chdir(ROOT)
    md_para_html("relatorio.md", "relatorio.html")
    md_para_html("ex4b_arquitetura_L4.md", "ex4b_arquitetura_L4.html")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "ex1b.ipynb"], check=True)
