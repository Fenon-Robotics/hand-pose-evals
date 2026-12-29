"""Generate the evaluation preview from the real inspector and export the public PDF."""

from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

out = Path(__file__).resolve().parents[2] / "docs/analysis"
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=sys.argv[1] if len(sys.argv) > 1 else None
    )
    page = browser.new_page(viewport=dict(width=1440, height=1000))
    page.on("pageerror", lambda e: print(e, flush=True))
    page.goto((out / "index.html").as_uri() + "#753bc114/89")
    page.wait_for_selector("#rack .active", timeout=8000)
    assert "Frame 89" in page.inner_text("#count")
    page.select_option("#lane", "pose")
    page.select_option("#call", "1")
    assert "Right" in page.locator("#call option:checked").inner_text()
    svg = page.evaluate(
        """()=>{const el=$('photo').cloneNode(true);el.setAttribute('viewBox','700 380 860 645');return new XMLSerializer().serializeToString(el)}"""
    )
    (out / "overlap.svg").write_text(svg)
    colors = page.evaluate("""()=>[0,7,15,23,31].map(i=>{
        const tile=$('rack').children[i]; const pixels=tile.querySelector('canvas').getContext('2d').getImageData(0,0,6,6).data
        return [tile.innerText,Array.from({length:36},(_,j)=>Array.from(pixels.slice(j*4,j*4+3)))]
    })""")
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 492 119">'
    for i, (name, rgb) in enumerate(colors):
        assert name in ["S00", "S07", "S15", "S23", "S31"]
        for j, (r, g, b) in enumerate(rgb):
            svg += f'<rect x="{i*100+j%6*15}" y="{j//6*15}" width="15" height="15" fill="rgb({r},{g},{b})" shape-rendering="crispEdges"/>'
        svg += f'<text x="{i*100+45}" y="111" text-anchor="middle" font-family="monospace" font-size="15">{name}</text>'
    (out / "energy.svg").write_text(svg + "</svg>")
    page.goto((out / "report.html").as_uri())
    page.evaluate("""document.querySelectorAll('a').forEach(a=>{
        if(a.textContent.startsWith('Open frame'))a.textContent=a.textContent.replace('Open frame','Frame').replace(' ↗','')
        if(a.href.startsWith('file:'))a.href='https://fenon-robotics.github.io/hand-pose-evals/analysis/'+a.getAttribute('href')
    })""")
    page.pdf(
        path=str(out / "report.pdf"),
        format="A4",
        print_background=True,
        margin=dict(top="14mm", left="13mm", bottom="14mm", right="13mm"),
    )
    browser.close()
