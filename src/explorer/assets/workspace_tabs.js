(function () {
    let dragged = null;
    let suppressClick = false;
    let pointer = null;
    let preview = null;

    function send(action) {
        if (window.dash_clientside && window.dash_clientside.set_props) {
            window.dash_clientside.set_props('workspace-tab-action', {
                data: Object.assign(action, {nonce: Date.now() + Math.random()})
            });
        }
    }

    function clearDrop() {
        document.querySelectorAll('.workspace-drop-before, .workspace-drop-end').forEach(node => {
            node.classList.remove('workspace-drop-before', 'workspace-drop-end');
        });
    }

    function destination(event) {
        const hit = document.elementFromPoint(event.clientX, event.clientY);
        const bar = hit && hit.closest('[data-workspace-side]');
        if (!bar) return null;
        const buttons = Array.from(bar.querySelectorAll('[data-workspace-tab]'))
            .filter(button => button.dataset.workspaceTab !== dragged);
        const before = buttons.find(button => {
            const bounds = button.getBoundingClientRect();
            return event.clientX < bounds.left + bounds.width / 2;
        });
        return {bar, before};
    }

    document.addEventListener('click', event => {
        const button = event.target.closest('[data-workspace-tab]');
        if (!button || suppressClick || button.getAttribute('aria-selected') === 'true') return;
        send({type:'select', tab:button.dataset.workspaceTab,
              side:button.closest('[data-workspace-side]').dataset.workspaceSide});
    });
    document.addEventListener('pointerdown', event => {
        const button = event.target.closest('[data-workspace-tab]');
        if (!button || event.button !== 0) return;
        pointer = {button, x:event.clientX, y:event.clientY, id:event.pointerId};
    });
    document.addEventListener('pointermove', event => {
        if (!pointer || pointer.id !== event.pointerId) return;
        if (!dragged) {
            if (Math.hypot(event.clientX-pointer.x, event.clientY-pointer.y) < 6) return;
            dragged = pointer.button.dataset.workspaceTab;
            suppressClick = true;
            pointer.button.setPointerCapture(event.pointerId);
            pointer.button.classList.add('workspace-dragging');
            preview = document.createElement('div');
            preview.className = 'workspace-drag-preview';
            preview.textContent = pointer.button.textContent;
            document.body.appendChild(preview);
        }
        event.preventDefault();
        preview.style.left = `${event.clientX+12}px`;
        preview.style.top = `${event.clientY+12}px`;
        const target = destination(event);
        clearDrop();
        if (!target) return;
        (target.before || target.bar).classList.add(target.before ? 'workspace-drop-before' : 'workspace-drop-end');
    });
    function finish(event) {
        if (!pointer || pointer.id !== event.pointerId) return;
        const target = dragged && event.type === 'pointerup' ? destination(event) : null;
        if (dragged && target) {
            event.preventDefault();
            send({type:'move', tab:dragged, side:target.bar.dataset.workspaceSide,
                  before:target.before ? target.before.dataset.workspaceTab : null});
        }
        if (pointer.button.hasPointerCapture(event.pointerId)) pointer.button.releasePointerCapture(event.pointerId);
        pointer.button.classList.remove('workspace-dragging');
        pointer = null;
        dragged = null;
        if (preview) preview.remove();
        preview = null;
        clearDrop();
        window.setTimeout(() => {suppressClick = false;}, 0);
    }
    document.addEventListener('pointerup', finish);
    document.addEventListener('pointercancel', finish);
    document.addEventListener('keydown', event => {
        const button = event.target.closest('[data-workspace-tab]');
        if (!button || !event.altKey || !['ArrowLeft','ArrowRight'].includes(event.key)) return;
        event.preventDefault();
        send({type:'move', tab:button.dataset.workspaceTab,
              side:event.key === 'ArrowLeft' ? 'left' : 'right', before:null});
    });
    // Reflow Plotly after a panel moves, becomes visible or changes width.
    function installResize() {
        if (!window.ResizeObserver) return;
        const observer = new ResizeObserver(() => window.dispatchEvent(new Event('resize')));
        function watch() {
            document.querySelectorAll('.workspace-panel').forEach(panel => {
                if (panel.dataset.dockResizeReady) return;
                panel.dataset.dockResizeReady = 'true';
                observer.observe(panel);
            });
        }
        new MutationObserver(watch).observe(document.documentElement, {childList:true, subtree:true});
        watch();
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', installResize);
    else installResize();
})();
