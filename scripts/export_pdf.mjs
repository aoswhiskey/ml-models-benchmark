/** Export reports/*.html to A4 PDF. Requires Node.js, Playwright and Chrome/Chromium. */
import { createRequire } from 'node:module';
import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const reports = path.join(root, 'reports');
const sources = process.argv.slice(2).length
  ? process.argv.slice(2).map(p => path.resolve(root, p))
  : readdirSync(reports).filter(p => p.endsWith('.html')).sort().map(p => path.join(reports, p));
if (!sources.length) throw new Error('No HTML reports found');

const candidates = [
  process.env.PDF_BROWSER_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
];
const executablePath = candidates.find(p => p && existsSync(p));
const browser = await chromium.launch({ headless: true, ...(executablePath ? { executablePath } : {}) });
const printCSS = `
@page { size: A4; margin: 15mm 14mm 18mm; }
@media print {
  * { box-sizing: border-box !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  html, body { width: auto !important; min-width: 0 !important; height: auto !important;
    margin: 0 !important; padding: 0 !important; background: white !important; color: #233441 !important; }
  body { font: 10pt/1.45 Arial, sans-serif !important; }
  main, article, #notebook, #notebook-container, .container {
    width: 100% !important; max-width: none !important; margin: 0 !important;
    padding: 0 !important; box-shadow: none !important; border: 0 !important; }
  .cell, .inner_cell, .input, .input_area, .output_wrapper, .output,
  .output_area, .output_subarea, .text_cell_render, .rendered_html, .table-scroll {
    display: block !important; width: 100% !important; min-width: 0 !important;
    max-width: none !important; height: auto !important; max-height: none !important;
    margin-left: 0 !important; margin-right: 0 !important; padding-left: 0 !important;
    padding-right: 0 !important; overflow: visible !important; flex: none !important;
    break-inside: auto !important; page-break-inside: auto !important; }
  .cell { padding: 0 !important; margin: 0 0 8pt !important; break-inside: auto !important; }
  .prompt, .anchor-link { display: none !important; }
  h1 { font-size: 22pt !important; line-height: 1.15 !important; margin: 0 0 14pt !important; color: #173b50 !important; }
  h2 { font-size: 15pt !important; line-height: 1.2 !important; margin: 18pt 0 9pt !important; color: #176c73 !important; }
  h3 { font-size: 11pt !important; margin: 12pt 0 6pt !important; }
  h1, h2, h3 { break-after: avoid-page !important; }
  p, li { font-size: 10pt !important; line-height: 1.45 !important; orphans: 3; widows: 3; }
  p { max-width: none !important; margin: 0 0 8pt !important; }
  ul, ol { padding-left: 18pt !important; margin: 0 0 9pt !important; }
  a { color: #176c73 !important; text-decoration: none !important; overflow-wrap: anywhere; }
  a[href]::after { content: none !important; }
  pre { font: 7.8pt/1.35 Consolas, 'DejaVu Sans Mono', monospace !important;
    white-space: pre-wrap !important; overflow-wrap: anywhere !important; word-break: break-word !important;
    padding: 7pt !important; margin: 5pt 0 9pt !important; border: 1px solid #dfe5e9 !important;
    background: #f5f7f9 !important; overflow: visible !important; max-height: none !important;
    break-inside: auto !important; page-break-inside: auto !important; }
  code { font-size: 0.9em !important; white-space: inherit !important; }
  table { width: 100% !important; max-width: 100% !important; table-layout: fixed !important;
    border-collapse: collapse !important; font: 8pt/1.3 Arial, sans-serif !important;
    margin: 6pt 0 12pt !important; break-inside: avoid-page !important; }
  th, td { width: auto !important; max-width: none !important; min-width: 0 !important;
    padding: 5pt 4pt !important; border: 1px solid #dce4e8 !important;
    vertical-align: top !important; white-space: normal !important;
    overflow-wrap: anywhere !important; word-break: normal !important; text-align: left !important; }
  thead { display: table-header-group !important; }
  th { background: #e8f0f3 !important; font-weight: 600 !important; }
  tr { break-inside: avoid !important; }
  table caption { caption-side: top; text-align: left; font: 8pt Arial; color: #607181; padding: 4pt 0; }
  img, svg { display: block !important; max-width: 100% !important; width: auto !important;
    height: auto !important; max-height: 225mm !important; object-fit: contain !important;
    margin: 8pt auto 12pt !important; break-inside: avoid-page !important; }
  .output_png, .output_area:has(img) { break-inside: avoid-page !important; }
  .note, .synthetic { padding: 8pt 10pt !important; break-inside: avoid-page; }
}
`;

try {
  for (const source of sources) {
    const page = await browser.newPage({ viewport: { width: 1000, height: 1200 } });
    // Reports are self-contained; exporting must not download remote assets.
    await page.route(/^https?:\/\//, route => route.abort());
    await page.goto(pathToFileURL(source).href, { waitUntil: 'load' });
    await page.emulateMedia({ media: 'print' });
    await page.addStyleTag({ content: printCSS });
    const stats = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(img => img.decode()));
      // The Excel HTML contains wide worksheet previews. Print tables and whole
      // charts as separate panels so their labels remain readable on paper.
      if (location.pathname.includes('/excel-statistical-modeling/')) {
        const previews = [...document.images];
        const sizes = [[2236, 929], [1300, 541], [2080, 589], [2850, 686], [3025, 686], [2850, 614]];
        if (previews.length !== sizes.length || previews.some((img, i) => img.naturalWidth !== sizes[i][0] || img.naturalHeight !== sizes[i][1])) {
          throw new Error('Worksheet preview dimensions changed; review the PDF panel layout before exporting');
        }
        const panels = [
          [[52, 104, 1092, 315], [1144, 420, 470, 73], [52, 493, 1092, 436], [1144, 493, 1092, 436]],
          [[0, 0, 1300, 541]],
          [[52, 128, 1092, 461], [[52, 128, 312, 461], [1144, 128, 936, 461]]],
          [[52, 153, 936, 533], [1144, 153, 1706, 460]],
          [[52, 153, 1248, 533], [1456, 153, 1569, 460]],
          [[52, 153, 936, 461], [1144, 153, 1706, 460]],
        ];
        previews.forEach((preview, index) => {
          const section = document.createElement('section');
          section.className = 'worksheet-print-section';
          section.style.breakBefore = index === 0 ? 'auto' : 'page';
          const heading = preview.previousElementSibling;
          if (heading?.tagName === 'H2') section.append(heading);
          for (const panel of panels[index]) {
            const pieces = Array.isArray(panel[0]) ? panel : [panel];
            const canvas = document.createElement('canvas');
            canvas.width = pieces.reduce((sum, p) => sum + p[2], 0);
            canvas.height = Math.max(...pieces.map(p => p[3]));
            const context = canvas.getContext('2d');
            let offset = 0;
            for (const [x, y, width, height] of pieces) {
              context.drawImage(preview, x, y, width, height, offset, 0, width, height);
              offset += width;
            }
            const image = new Image();
            image.src = canvas.toDataURL('image/png');
            image.alt = heading?.textContent || 'Лист Excel';
            section.append(image);
          }
          preview.replaceWith(section);
        });
        await Promise.all([...document.images].map(img => img.decode()));
      }
      let splitTables = 0;
      for (const table of [...document.querySelectorAll('table')]) {
        const rows = [...table.rows];
        const width = Math.max(...rows.map(row => row.cells.length));
        if (width <= 7) continue;
        if (!rows.every(row => row.cells.length === width && [...row.cells].every(c => c.colSpan === 1 && c.rowSpan === 1))) {
          throw new Error('Wide table with merged cells requires manual layout');
        }
        const headers = [...rows[0].cells].map(c => c.textContent.trim());
        const keys = [0];
        for (const label of ['model', 'candidate_id', 'cluster', 'Неделя', 'Период', 'subset']) {
          const index = headers.indexOf(label);
          if (index > 0) { keys.push(index); break; }
        }
        const columns = headers.map((_, i) => i).filter(i => !keys.includes(i));
        const perPart = 7 - keys.length;
        const parts = Math.ceil(columns.length / perPart);
        for (let offset = 0; offset < columns.length; offset += perPart) {
          const selected = [...keys, ...columns.slice(offset, offset + perPart)];
          const copy = table.cloneNode(true);
          for (const row of copy.rows) {
            [...row.cells].forEach((cell, index) => { if (!selected.includes(index)) cell.remove(); });
          }
          const caption = document.createElement('caption');
          caption.textContent = `Широкая таблица: часть ${Math.floor(offset / perPart) + 1} из ${parts}`;
          copy.prepend(caption);
          table.before(copy);
        }
        table.remove();
        splitTables++;
      }
      // Resolve local document links against the published repository, not a local drive.
      const repo = location.pathname.split('/').filter(Boolean).slice(-3, -2)[0];
      for (const link of document.querySelectorAll('a[href]')) {
        const href = link.getAttribute('href');
        if (href && !/^(?:https?:|mailto:|#)/i.test(href)) {
          const resolved = new URL(href, location.href);
          const marker = '/' + repo + '/';
          const index = resolved.pathname.lastIndexOf(marker);
          if (index >= 0) link.href = 'https://github.com/aoswhiskey/' + repo + '/blob/main/' + resolved.pathname.slice(index + marker.length);
        }
      }
      return { images: document.images.length, splitTables, title: document.title };
    });
    const destination = source.replace(/\.html$/i, '.pdf');
    if (path.basename(root) === 'excel-statistical-modeling') {
      await page.addStyleTag({ content: '@page { size: A4 landscape; }' });
    }
    await page.pdf({ path: destination, format: 'A4', preferCSSPageSize: true,
      printBackground: true, displayHeaderFooter: true,
      headerTemplate: '<span></span>',
      footerTemplate: '<div style="font:8px Arial;color:#607181;text-align:center;width:100%"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
      margin: { top: '15mm', right: '14mm', bottom: '18mm', left: '14mm' },
      tagged: true, outline: true });
    console.log(JSON.stringify({ file: path.relative(root, destination), ...stats }));
    await page.close();
  }
} finally {
  await browser.close();
}
