(() => {
  // This is a browser-only courtesy gate, not server-enforced access control.
  const password = 'neumann';
  const names = {'text-dataset-distillation':'Text dataset distillation','crafter-curriculum':'Teaching by Curriculum','mitigating-reward-hacking':'Mitigating Reward Hacking'};
  const root = new URL('../', document.currentScript.src);
  const storageKey = 'task-access-v1:' + root.pathname;
  let unlocked = false;
  function isUnlocked() {
    try { return unlocked || localStorage.getItem(storageKey) === 'unlocked'; }
    catch { return unlocked; }
  }
  function taskFor(url) {
    if (url.origin !== root.origin || !url.pathname.startsWith(root.pathname)) return '';
    const task = url.pathname.slice(root.pathname.length).split('/')[0];
    return Object.hasOwn(names, task) ? task : '';
  }
  const currentTask = taskFor(new URL(location.href));
  if (currentTask && !isUnlocked()) document.documentElement.classList.add('task-lock-pending');

  function init() {
    const dialog = document.createElement('dialog');
    dialog.className = 'task-lock-dialog';
    dialog.setAttribute('aria-labelledby', 'lock-title');
    dialog.setAttribute('aria-describedby', 'lock-description');
    dialog.innerHTML = `<button class="close-lock" type="button" aria-label="Close password prompt">×</button>
      <div class="lock-badge" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/></svg></div>
      <h2 id="lock-title">Unlock this task</h2><p id="lock-description">Enter the password to read this task.</p>
      <form><label for="task-password">Password</label><input id="task-password" type="password" name="password" autocomplete="current-password" required aria-describedby="lock-error">
      <p class="lock-error" id="lock-error" role="alert"></p><button class="unlock-button" type="submit">Unlock task</button></form>`;
    document.body.append(dialog);
    const input = dialog.querySelector('input'), error = dialog.querySelector('.lock-error');
    let destination = '', direct = false;
    function open(path, isDirect = false) {
      const url = new URL(path, location.href);
      const task = taskFor(url);
      if (!task) return;
      destination = url.href;
      direct = isDirect;
      dialog.querySelector('h2').textContent = names[task];
      input.value = ''; error.textContent = ''; input.removeAttribute('aria-invalid');
      if (!dialog.open) dialog.showModal();
      document.documentElement.classList.remove('task-lock-pending');
      input.focus();
    }
    function finish() {
      input.value = '';
      if (direct) {
        direct = false;
        dialog.close();
      } else {
        location.href = destination;
      }
    }
    document.querySelectorAll('a[data-task-locked]').forEach(link => link.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || isUnlocked()) return;
      event.preventDefault();
      open(link.href);
    }));
    dialog.querySelector('.close-lock').addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => { if (direct) location.href = root.href; });
    dialog.addEventListener('click', event => {
      const r = dialog.getBoundingClientRect();
      if (event.target === dialog && (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom)) dialog.close();
    });
    input.addEventListener('input', () => { error.textContent = ''; input.removeAttribute('aria-invalid'); });
    dialog.querySelector('form').addEventListener('submit', event => {
      event.preventDefault();
      if (input.value === password) {
        unlocked = true;
        try { localStorage.setItem(storageKey, 'unlocked'); } catch {}
        finish();
      } else {
        error.textContent = 'That password doesn’t match. Try again.';
        input.setAttribute('aria-invalid', 'true'); input.focus(); input.select();
      }
    });
    window.addEventListener('storage', event => {
      if (event.key === storageKey && isUnlocked() && dialog.open) finish();
    });
    if (currentTask && !isUnlocked()) open(location.href, true);
    else document.documentElement.classList.remove('task-lock-pending');
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, {once:true});
  else init();
})();
