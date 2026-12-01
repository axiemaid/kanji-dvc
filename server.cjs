const express = require('express');
const path = require('path');
const fs = require('fs');
const os = require('os');
const { execSync } = require('child_process');

const app = express();
const PORT = 3061;

const ROOT = __dirname;
const INBOX = path.join(ROOT, 'inbox');
const OUTPUT = path.join(ROOT, 'output');
const TEMPLATES = path.join(ROOT, '..', 'kanji-finder', 'templates');

for (const d of [INBOX, OUTPUT]) {
  if (!fs.existsSync(d)) fs.mkdirSync(d, { recursive: true });
}

process.env.HOME = os.homedir();
const PYTHON = '/Library/Developer/CommandLineTools/usr/bin/python3';

app.use(express.json());
app.use('/output', express.static(OUTPUT));
app.use(express.static(path.join(ROOT, 'static')));

// List inbox + processed
app.get('/api/files', (req, res) => {
  const inbox = fs.readdirSync(INBOX)
    .filter(f => /\.(jpg|jpeg|png|bmp|webp|heic)$/i.test(f) && !f.startsWith('.'))
    .map(f => {
      const st = fs.statSync(path.join(INBOX, f));
      return { name: f, size: st.size, mtime: st.mtime.toISOString() };
    })
    .sort((a, b) => new Date(b.mtime) - new Date(a.mtime));

  const processed = fs.readdirSync(OUTPUT)
    .filter(f => f.endsWith('-result.json'))
    .map(f => {
      const base = f.replace('-result.json', '');
      const st = fs.statSync(path.join(OUTPUT, f));
      return { name: base, size: st.size, mtime: st.mtime.toISOString() };
    })
    .sort((a, b) => new Date(b.mtime) - new Date(a.mtime));

  res.json({ inbox, processed });
});

// Serve inbox image
app.get('/api/image/:filename', (req, res) => {
  const fp = path.join(INBOX, req.params.filename);
  if (!fs.existsSync(fp)) return res.status(404).send('Not found');
  const ext = path.extname(fp).toLowerCase();
  const types = {
    '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png',
    '.bmp': 'image/bmp', '.webp': 'image/webp', '.heic': 'image/heic'
  };
  res.setHeader('Content-Type', types[ext] || 'application/octet-stream');
  fs.createReadStream(fp).pipe(res);
});

// Process single image
app.post('/api/process', (req, res) => {
  const filename = req.body.filename;
  if (!filename) return res.status(400).json({ error: 'No filename' });

  const srcPath = path.join(INBOX, filename);
  if (!fs.existsSync(srcPath)) return res.status(404).json({ error: 'File not found' });

  const basename = path.basename(filename, path.extname(filename));

  try {
    const script = path.join(__dirname, 'dvc.py');
    execSync(`${PYTHON} "${script}" --inbox "${INBOX}" --output "${OUTPUT}" --templates "${TEMPLATES}"`, {
      timeout: 120000,
      encoding: 'utf-8',
      maxBuffer: 20 * 1024 * 1024,
      env: { ...process.env, PYTHONPATH: ROOT }
    });

    const resultFile = path.join(OUTPUT, `${basename}-result.json`);
    let result = {};
    if (fs.existsSync(resultFile)) result = JSON.parse(fs.readFileSync(resultFile, 'utf-8'));

    res.json({ success: true, basename, result });
  } catch (err) {
    console.error('Process error:', err.message);
    res.json({ success: false, error: err.message.substring(0, 500) });
  }
});

// Process all inbox images
app.post('/api/process-all', (req, res) => {
  const script = path.join(__dirname, 'dvc.py');
  try {
    const output = execSync(
      `${PYTHON} "${script}" --inbox "${INBOX}" --output "${OUTPUT}" --templates "${TEMPLATES}"`,
      {
        timeout: 300000,
        encoding: 'utf-8',
        maxBuffer: 50 * 1024 * 1024,
        env: { ...process.env, PYTHONPATH: ROOT }
      }
    );
    console.log(output.substring(-2000));

    res.json({ success: true, output: output.substring(0, 5000) });
  } catch (err) {
    console.error('Process-all error:', err.message);
    res.json({ success: false, error: err.message.substring(0, 500) });
  }
});

// Compare all patterns
app.get('/api/compare', (req, res) => {
  try {
    const script = path.join(__dirname, 'dvc.py');
    const output = execSync(
      `${PYTHON} "${script}" --compare-only --output "${OUTPUT}"`,
      {
        timeout: 60000,
        encoding: 'utf-8',
        maxBuffer: 20 * 1024 * 1024,
        env: { ...process.env, PYTHONPATH: ROOT }
      }
    );
    // The script prints the report path; load it
    const reportFile = path.join(OUTPUT, 'comparison-report.json');
    if (fs.existsSync(reportFile)) {
      const report = JSON.parse(fs.readFileSync(reportFile, 'utf-8'));
      res.json(report);
    } else {
      res.json({ error: 'No report generated' });
    }
  } catch (err) {
    res.json({ error: err.message.substring(0, 500) });
  }
});

// Upload endpoint (drag-and-drop)
app.post('/api/upload', (req, res) => {
  const filename = req.headers['x-filename'];
  if (!filename) return res.status(400).json({ error: 'No filename' });
  const dest = path.join(INBOX, filename);
  const chunks = [];
  req.on('data', c => chunks.push(c));
  req.on('end', () => {
    fs.writeFileSync(dest, Buffer.concat(chunks));
    res.json({ success: true, filename });
  });
});

app.listen(PORT, () => {
  console.log(`Kanji DVC running on http://localhost:${PORT}`);
  console.log(`Inbox: ${INBOX}`);
  console.log(`Output: ${OUTPUT}`);
});
