// Local display state only. Dragging a node never edits the input graph.
export default function({ parentElement, data }) {
  const get = selector => parentElement.querySelector(selector);
  const svg = get(".graph"), scene = get(".scene");
  const signature = JSON.stringify(data);
  if (svg.graphSignature === signature) return svg.disconnectPreview;
  svg.disconnectPreview?.();
  svg.graphSignature = signature;
  scene.replaceChildren();
  const { nodes, edges, directed } = data;
  get(".kind").textContent = directed ? "Directed" : "Undirected";
  const radius = nodes.length <= 12 ? 17 : nodes.length <= 45 ? 10 : 5;
  function element(parent, tag, attrs, text) {
    const el = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  }
  const paths = edges.map(([u,v,w,d]) => {
    const path = element(scene, "path", {
      stroke: "#899abb", "stroke-width": nodes.length > 45 ? 1 : 1.6, fill: "none",
      "marker-end": directed ? "url(#arrow)" : "none"
    });
    element(path, "title", {}, nodes[u][0] + (directed ? " → " : " — ") + nodes[v][0]
        + "\nWeight: " + w + "\nDistance: " + d);
    return path;
  });
  const groups = nodes.map(([name], i) => {
    const g = element(scene, "g", {class:"node", "data-id":i});
    element(g, "title", {}, name);
    element(g, "circle", {r:radius, fill:"url(#indigo)", stroke:"white", "stroke-width":2});
    element(g, "text", {"font-size":Math.min(14, radius, 2.6*radius / name.length)}, name);
    return g;
  });
  let points, zoom, tx, ty, drag;
  function transform() {
    scene.setAttribute("transform", `translate(${tx} ${ty}) scale(${zoom})`);
  }
  function draw() {
    points.forEach(([x,y], i) => groups[i].setAttribute("transform", `translate(${x} ${y})`));
    edges.forEach(([u,v,,,reverse], i) => {
      const [x,y] = points[u], [a,b] = points[v];
      const len = Math.hypot(a-x,b-y);
      if (u === v) {
        paths[i].setAttribute("d", `M${x-radius} ${y} c-35 -46 35 -46 ${2*radius} 0`);
        return;
      }
      if (len < 2*radius) { paths[i].setAttribute("d",""); return; }
      const dx = (a-x)/len, dy = (b-y)/len;
      const offset = reverse ? Math.min(17,len*.15) : 0;
      const cx = (x+a)/2 - dy*offset, cy = (y+b)/2 + dx*offset;
      const t = (radius+2)/Math.hypot(len/2,offset);
      paths[i].setAttribute("d", `M${x+(cx-x)*t} ${y+(cy-y)*t} Q${cx} ${cy} ${a+(cx-a)*t} ${b+(cy-b)*t}`);
    });
    transform();
  }
  function reset() {
    const width = svg.clientWidth, height = svg.clientHeight;
    const circular = get("select").selectedIndex === 1;
    const rx = Math.max(10, Math.min(width*.36, circular ? 99 : 238));
    points = nodes.map(([,x,y],i) => {
      const angle = i*2*Math.PI/nodes.length;
      return circular ? [rx*Math.cos(angle), 99*Math.sin(angle)] : [rx*x, 94*y];
    });
    tx = width/2; ty = height/2; zoom = 1;
    draw();
  }
  function scale(factor) {
    const next = Math.min(5, Math.max(.4, zoom*factor));
    tx = svg.clientWidth/2 + (tx-svg.clientWidth/2)*next/zoom;
    ty = svg.clientHeight/2 + (ty-svg.clientHeight/2)*next/zoom;
    zoom = next; transform();
  }
  svg.onpointerdown = e => {
    if (!e.isPrimary) return;
    svg.setPointerCapture(e.pointerId);
    drag = {id:e.target.closest(".node")?.dataset.id, x:e.clientX, y:e.clientY};
  };
  svg.onpointermove = e => {
    if (!drag || !e.isPrimary) return;
    const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.id === undefined) { tx += dx; ty += dy; transform(); }
    else { points[drag.id][0] += dx/zoom; points[drag.id][1] += dy/zoom; draw(); }
  };
  svg.onlostpointercapture = () => { drag = null; };
  get("#plus").onclick = () => scale(1.25);
  get("#minus").onclick = () => scale(.8);
  get("#reset").onclick = get("select").onchange = reset;
  const labels = get("#labels");
  function showLabels(show) {
    labels.setAttribute("aria-pressed", String(show));
    scene.querySelectorAll("text").forEach(t => t.style.display = show ? "" : "none");
  }
  labels.onclick = () => showLabels(labels.getAttribute("aria-pressed") !== "true");
  showLabels(nodes.length <= 40);
  get("select").selectedIndex = 0;
  reset();
  const observer = new ResizeObserver(reset);
  observer.observe(svg);
  svg.disconnectPreview = () => observer.disconnect();
  return svg.disconnectPreview;
}
