import os, subprocess
from flask import Flask, render_template_string, request

App = Flask(__name__, static_folder='static')

DEFAULT_GGUF_URL = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf"

@App.route('/', methods=['GET', 'POST'])
def index():
    # Capture form values (persist on re-render)
    zotero_api_key = ''
    library_type = 'user'
    library_id = ''
    storage_dir = ''
    user_email = ''
    gguf_model_url = DEFAULT_GGUF_URL
    message = None
    submission_result = None

    if request.method == 'POST':
        zotero_api_key = (request.form.get('zotero_api_key') or '').strip()
        library_type = (request.form.get('library_type') or 'user').strip().lower()
        library_id = (request.form.get('library_id') or '').strip()
        storage_dir = (request.form.get('storage_dir') or '').strip()
        user_email = (request.form.get('user_email') or '').strip()
        gguf_model_url = (request.form.get('gguf_model_url') or '').strip()
        # Phase 1: minimal validation then submit static_job.slurm
        errors = []
        if not zotero_api_key:
            errors.append('Zotero API key missing')
        if library_type not in ('user','group'):
            errors.append('Library type must be user or group')
        if not library_id:
            errors.append('Library ID missing')
        if not storage_dir:
            errors.append('Storage directory missing')
        if errors:
            message = ' | '.join(errors)
        else:
            storage_dir = os.path.abspath(storage_dir)
            os.makedirs(storage_dir, exist_ok=True)
            job_script = os.path.join(os.path.dirname(__file__), 'static_job.slurm')
            env = os.environ.copy()
            env.update({
                'ZOTERO_API_KEY': zotero_api_key,
                'ZOTERO_LIBRARY_TYPE': library_type,
                'ZOTERO_LIBRARY_ID': library_id,
                'STORAGE_DIR': storage_dir,
                'GGUF_MODEL_URL': gguf_model_url,
            })
            try:
                # Add email notification flag if email is provided
                email_flag = f" --mail-type=END --mail-user={user_email}" if user_email else ""
                cmd = f"cd {os.path.dirname(job_script)} && sbatch{email_flag} {job_script}"
                submission_result = subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT, env=env).strip()
                message = f"Job submitted: {submission_result}"
            except subprocess.CalledProcessError as e:
                message = f"Submission failed: {e.output.strip()}"

    return render_template_string('''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Zembed</title>
  <link rel="icon" type="image/png" href="{{ url_for('static', filename='icon.png') }}">
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
  <style>
    body { padding:2rem; font-family: system-ui, Arial, sans-serif; }
    h1 { font-weight:300; color:#3949ab; }
    input, select { background:#f3f4f6; }
    .placeholder-note { font-size:.9rem; color:#666; }
  </style>
</head>
<body>
  <div class="container" style="max-width:760px;">
    <div class="d-flex align-items-center mb-3">
      <img src="{{ url_for('static', filename='icon.png') }}" alt="App Icon" style="width:40px;height:40px;margin-right:12px;">
      <h1 class="mb-0">Zembed</h1>
    </div>
    <p class="text-muted mb-4">This app will process PDFs from your Zotero library and turns them into searchable embeddings in ChromaDB. You can bring your own embedding model and the tasks run in fox.</p>
    {% if message %}
      <div class="alert {{ 'alert-danger' if 'failed' in message.lower() or 'missing' in message.lower() else 'alert-info' }}">{{ message }}</div>
    {% endif %}
    <div class="p-4 mb-4 border rounded" style="background:#fafbfc;">
      <form method="POST" class="row g-3">
        <div class="col-md-6">
          <label class="form-label">Zotero API Key</label>
          <input type="password" name="zotero_api_key" class="form-control" placeholder="API key" value="{{ zotero_api_key }}">
        </div>
        <div class="col-md-3">
          <label class="form-label">Library Type</label>
          <select name="library_type" class="form-select">
            <option value="user" {% if library_type=='user' %}selected{% endif %}>user</option>
            <option value="group" {% if library_type=='group' %}selected{% endif %}>group</option>
          </select>
        </div>
        <div class="col-md-3">
          <label class="form-label">Library ID</label>
          <input name="library_id" class="form-control" placeholder="e.g. 123456" value="{{ library_id }}">
        </div>
        <div class="col-12">
          <label class="form-label">Storage directory</label>
          <input name="storage_dir" class="form-control" placeholder="/path/to/storage" value="{{ storage_dir }}">
        </div>
        <div class="col-12">
          <label class="form-label">GGUF Model URL</label>
          <input name="gguf_model_url" class="form-control" placeholder="{{ default_gguf_url }}" value="{{ gguf_model_url }}">
          <small class="text-muted">You can bring your own model! Paste a URL to a GGUF embedding model file. </small>
        </div>
        <div class="col-12">
          <label class="form-label">Email address (optional)</label>
          <input type="email" name="user_email" class="form-control" placeholder="your.email@example.com" value="{{ user_email }}">
          <small class="text-muted">Receive email notification when the embedding job in fox finishes.</small>
        </div>
        <div class="col-12">
          <button class="btn btn-primary" type="submit">Submit Job</button>
        </div>
      </form>
    </div>
  </div>
</body>
</html>
''',
        zotero_api_key=zotero_api_key,
        library_type=library_type,
        library_id=library_id,
        storage_dir=storage_dir,
        user_email=user_email,
        gguf_model_url=gguf_model_url,
        default_gguf_url=DEFAULT_GGUF_URL,
        message=message,
        submission_result=submission_result,
    )

if __name__ == '__main__':
    App.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=True)
