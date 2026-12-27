// Turns the elaborated design from Yosys into one web page with a schematic of every module.
//   node kc705/schematic.mjs rtl.json stat.json <elkjs directory> out.html
// Two views per module: "full" has every cell; "overview" has only registers, memories and
// blocks, with the logic between them folded into the wires and repeated parts drawn once.
import { readFileSync, writeFileSync } from "node:fs";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { createRequire } from "node:module";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const short = t => { const m = /^\$paramod(?:\$[0-9a-f]+)?\\(\w+)/.exec(t); return m ? m[1] : t; };
const isReg = t => /^\$(a|s|al)?dff/.test(t) || /^\$dffsr/.test(t);
const isMem = t => t.startsWith("$mem");
const OP = { $add: "+", $sub: "−", $mul: "×", $div: "÷", $mod: "%", $eq: "=", $ne: "≠", $lt: "<", $le: "≤", $gt: ">", $ge: "≥",
    $shl: "<<", $sshl: "<<", $shr: ">>", $sshr: ">>>", $shiftx: "[i]", $shift: ">>", $neg: "−x", $xor: "^", $reduce_xor: "^" };
const shape = t => t.startsWith("$paramod") ? "block" : /^\$(logic_|reduce_)?and$/.test(t) ? "and" : /^\$(logic_|reduce_)?or$|^\$reduce_bool$/.test(t) ? "or"
    : /^\$(logic_)?not$/.test(t) ? "not" : /^\$p?mux$/.test(t) ? "mux" : isReg(t) ? "reg" : isMem(t) ? "mem" : t[0] === "$" ? "op" : "block";

function analyse(mod) {
    // Best name of every bit: a name from the source code, whole signals before parts
    const name = new Map();
    const nets = Object.entries(mod.netnames).filter(([, n]) => !n.hide_name)
        .sort((a, b) => (a[0].split(/[.\[]/).length - b[0].split(/[.\[]/).length) || a[0].length - b[0].length);
    for (const [n, { bits }] of nets) bits.forEach((b, i) => { if (typeof b === "number" && !name.has(b)) name.set(b, [n, i, bits.length]); });
    const label = bits => {
        const f = name.get(bits[0]), l = name.get(bits.at(-1));
        if (!f) return "";
        if (!l || l[0] !== f[0]) return f[0] + " …";
        return f[2] === bits.length ? f[0] : `${f[0]}[${l[1] === f[1] ? f[1] : l[1] + ":" + f[1]}]`;
    };
    const nodes = [], driver = new Map();
    const add = (id, kind, title, type, src, pins) => {
        const n = { id, kind, title, type, src, pins, i: nodes.length };
        nodes.push(n);
        for (const p of pins) if (p.out) p.bits.forEach((b, i) => { if (typeof b === "number") driver.set(b, [n, p, i]); });
        return n;
    };
    for (const [n, p] of Object.entries(mod.ports))
        add("port " + n, p.direction === "input" ? "in" : "out", n, "", "", [{ name: n, out: p.direction === "input", bits: p.bits }]);
    for (const [n, c] of Object.entries(mod.cells)) {
        if (c.type === "$scopeinfo") continue;
        const kind = shape(c.type), pins = [];
        for (const [p, bits] of Object.entries(c.connections)) {
            const out = c.port_directions[p] === "output";
            if (bits.length && !(kind === "mem" && !out && bits.every(b => typeof b === "string"))) pins.push({ name: p, out, bits });
        }
        const src = (c.attributes.src || "").split("|")[0].replace(/^.*\//, "").replace(/\.\d+-.*$/, "");
        const q = c.connections.Q;
        add(n, kind, n[0] !== "$" ? n : kind === "reg" ? label(q) : "", kind === "block" ? short(c.type) : c.type, src, pins);
    }
    const fanout = new Map();
    for (const n of nodes) for (const p of n.pins) if (!p.out) for (const b of new Set(p.bits)) if (typeof b === "number") fanout.set(b, (fanout.get(b) || 0) + 1);
    const clockLike = b => { const d = driver.get(b); return !!name.get(b) && d && d[1].bits.length === 1 && /^(a?clk|rst|aresetn|reset)$/.test(name.get(b)[0]); };
    return { nodes, driver, label, clockLike, tagged: b => clockLike(b) || (fanout.get(b) > 24 && !!name.get(b) && driver.get(b)?.[1].bits.length === 1) };
}

const constant = bits => {
    const s = [...bits].reverse().join("");
    if (bits.length === 1) return s;
    return /[xz]/.test(s) ? (/^x+$/.test(s) ? "x" : `${bits.length}'b${s}`) : `${bits.length}'h${BigInt("0b" + s).toString(16)}`;
};

function fullView(mod) {
    const { nodes, driver, label, tagged } = analyse(mod);
    const edges = new Map(), count = { bits: 0, wire: 0, constant: 0, tag: 0, open: 0 };
    for (const n of nodes) for (const p of n.pins) {
        p.tag = [];
        if (p.out) { if (p.bits.length === 1 && tagged(p.bits[0])) p.tag.push(label(p.bits)); continue; }
        count.bits += p.bits.length;
        for (let i = 0; i < p.bits.length;) {      // runs of bits with one origin
            const b = p.bits[i]; let j = i + 1;
            if (typeof b === "string") {
                while (j < p.bits.length && typeof p.bits[j] === "string") j++;
                p.tag.push(constant(p.bits.slice(i, j))); count.constant += j - i;
            } else if (!driver.has(b)) { p.tag.push("undriven"); count.open++; }
            else if (tagged(b)) { p.tag.push(label([b])); count.tag++; }
            else {
                const [dn, dp, di] = driver.get(b);
                while (j < p.bits.length && typeof p.bits[j] === "number" && driver.get(p.bits[j])?.[1] === dp && driver.get(p.bits[j])[2] === di + j - i && !tagged(p.bits[j])) j++;
                const key = `${dn.i}.${dn.pins.indexOf(dp)}-${n.i}.${n.pins.indexOf(p)}`;
                const e = edges.get(key) || { from: [dn, dp], to: [n, p], names: [], width: 0 };
                e.names.push(label(p.bits.slice(i, j))); e.width += j - i; edges.set(key, e); count.wire += j - i;
            }
            i = j;
        }
        p.tag = [...new Set(p.tag)];
    }
    if (count.bits !== count.wire + count.constant + count.tag + count.open) throw Error("connections lost");
    return { nodes, edges: [...edges.values()], count };
}

function overview(mod) {
    const { nodes, driver, clockLike } = analyse(mod);
    const keep = n => ["in", "out", "reg", "mem", "block"].includes(n.kind), groups = new Map(), of = new Map();
    for (const n of nodes) {
        if (!keep(n) || (n.kind === "in" && clockLike(n.pins[0].bits[0]))) continue;
        const title = n.title.replace(/\[\d+(:\d+)?\]/g, "[*]"), key = n.kind + "|" + n.type.replace(/^\$.*/, "") + "|" + (title || n.id);
        let g = groups.get(key);
        if (!g) { g = { kind: n.kind, title, type: n.type, src: n.src, members: [], pins: [], i: groups.size }; groups.set(key, g); }
        g.members.push(n); of.set(n, g);
    }
    const pin = (g, p, name) => {
        let q = g.pins.find(x => x.name === name && x.out === p.out);
        if (!q) g.pins.push(q = { name, out: p.out, bits: p.bits, tag: [] });
        return q;
    };
    const memo = new Map();
    const sources = bits => {                      // registers, blocks and ports that decide these bits
        const found = new Map();
        for (const b of new Set(bits)) {
            const d = driver.get(b);
            if (!d || clockLike(b)) continue;
            if (keep(d[0])) { const k = d[0].i + "." + d[1].name; if (!found.has(k)) found.set(k, [d[0], d[1], true]); continue; }
            if (!memo.has(d[0])) {
                memo.set(d[0], new Map());         // stops at combinational loops
                memo.set(d[0], sources(d[0].pins.filter(p => !p.out).flatMap(p => p.bits)));
            }
            for (const [k, v] of memo.get(d[0])) if (!found.has(k)) found.set(k, [v[0], v[1], false]);
        }
        return found;
    };
    const edges = new Map();
    for (const [n, g] of of) for (const p of n.pins) {
        if (p.out || (n.kind === "reg" && p.name !== "D") || /^(CLK|RD_CLK|WR_CLK)$/.test(p.name) || (p.bits.length === 1 && clockLike(p.bits[0]))) continue;
        for (const [sn, sp, direct] of sources(p.bits).values()) {
            const sg = of.get(sn);
            if (!sg || sg === g) continue;
            const a = pin(sg, sp, sn.kind === "in" ? sg.title : sp.name), b = pin(g, p, n.kind === "out" ? g.title : p.name);
            const key = `${sg.i}.${sg.pins.indexOf(a)}-${g.i}.${g.pins.indexOf(b)}`;
            const e = edges.get(key) || { from: [sg, a], to: [g, b], names: [], width: Math.min(a.bits.length, b.bits.length), logic: true };
            if (direct) e.logic = false;
            edges.set(key, e);
        }
    }
    const list = [...groups.values()].filter(g => g.pins.length || g.kind === "block");
    list.forEach(g => { g.count = g.members.length; if (g.kind === "reg") g.width = g.members.reduce((s, m) => s + m.pins.find(p => p.name === "Q").bits.length, 0); });
    return { nodes: list, edges: [...edges.values()] };
}

function size(n) {
    const text = (s, c = 6.3) => s.length * c, ins = n.pins.filter(p => !p.out), outs = n.pins.filter(p => p.out);
    const rows = Math.max(ins.length, outs.length, 1);
    const place = (list, x, y0, step) => list.forEach((p, i) => { p.x = x; p.y = Math.round(y0 + i * step); });
    if (n.kind === "in" || n.kind === "out") {
        n.w = Math.round(text(n.title, 7) + 26); n.h = 22; place(n.pins, n.kind === "in" ? n.w : 0, 11, 0);
    } else if (n.kind === "block" || n.kind === "mem") {
        const wide = l => Math.max(0, ...l.map(p => text(p.name)));
        n.w = Math.round(Math.max(wide(ins) + wide(outs) + 44, text(n.title, 7.5) + 20, text(n.type, 7) + 20, 110));
        n.h = 44 + rows * 18 + 6; place(ins, 0, 53, 18); place(outs, n.w, 53, 18);
    } else if (n.kind === "reg") {
        n.w = 58; n.h = Math.max(46, rows * 14 + 12); place(ins, 0, 13, 14); place(outs, n.w, 13, 0);
    } else {
        n.w = n.kind === "mux" ? 26 : n.kind === "op" ? 40 : 34;
        n.h = Math.max(n.kind === "mux" ? 44 : 28, ins.length * 14 + 6);
        place(ins, 0, n.h / (ins.length + 1), n.h / (ins.length + 1)); place(outs, n.w, n.h / 2, 0);
    }
}

async function layout(elk, view) {
    view.nodes.forEach((n, i) => { n.i = i; size(n); });
    const left = n => Math.max(0, ...n.pins.filter(p => !p.out && p.tag?.length).map(p => p.tag.join(",").length * 5.6 + 14));
    const right = n => Math.max(0, ...n.pins.filter(p => p.out && p.tag?.length).map(p => p.tag.join(",").length * 5.6 + 14));
    const pid = (n, p) => `${n.i}.${n.pins.indexOf(p)}`;
    // Room for the labels at the pins and the name below is part of the box that ELK places
    const box = view.nodes.map(n => ({ n, l: Math.min(left(n), 190), r: Math.min(right(n), 190), b: n.kind === "reg" ? 14 : 0 }));
    const g = await elk.layout({
        id: "root", layoutOptions: { "elk.algorithm": "layered", "elk.direction": "RIGHT", "elk.edgeRouting": "ORTHOGONAL",
            "elk.spacing.nodeNode": "18", "elk.layered.spacing.nodeNodeBetweenLayers": "34", "elk.spacing.edgeEdge": "7", "elk.spacing.edgeNode": "10",
            "elk.layered.spacing.edgeEdgeBetweenLayers": "7", "elk.layered.spacing.edgeNodeBetweenLayers": "10",
            "elk.layered.thoroughness": view.edges.length > 700 ? "2" : "10", "elk.separateConnectedComponents": "true" },
        children: box.map(({ n, l, r, b }) => ({ id: "n" + n.i, width: n.w + l + r, height: n.h + b,
            layoutOptions: { "elk.portConstraints": "FIXED_POS", ...(n.kind === "in" ? { "elk.layered.layering.layerConstraint": "FIRST" } : n.kind === "out" ? { "elk.layered.layering.layerConstraint": "LAST" } : {}) },
            ports: n.pins.map(p => ({ id: pid(n, p), x: p.out ? n.w + l + r : 0, y: p.y, width: 0, height: 0, layoutOptions: { "elk.port.side": p.out ? "EAST" : "WEST" } })) })),
        edges: view.edges.map((e, i) => ({ id: "e" + i, sources: [pid(...e.from)], targets: [pid(...e.to)] })),
    });
    const R = Math.round;
    g.children.forEach((c, i) => { view.nodes[i].x = R(c.x + box[i].l); view.nodes[i].y = R(c.y); });
    const out = {
        w: R(g.width), h: R(g.height), count: view.count,
        nodes: view.nodes.map(n => ({ k: n.kind, t: n.title, m: n.type, s: n.src, c: n.count, b: n.width, x: n.x, y: n.y, w: n.w, h: n.h, op: OP[n.type],
            p: n.pins.map(p => [p.name, p.out ? 1 : 0, p.x, p.y, p.bits.length, (p.tag || []).join(", ")]) })),
        edges: g.edges.map((e, i) => {
            const v = view.edges[i], s = e.sections[0], a = v.from, b = v.to;
            const pts = [[a[0].x + a[1].x, a[0].y + a[1].y], [s.startPoint.x, s.startPoint.y], ...(s.bendPoints || []).map(p => [p.x, p.y]), [s.endPoint.x, s.endPoint.y], [b[0].x + b[1].x, b[0].y + b[1].y]].map(p => p.map(R));
            if (e.sections.length !== 1 || Math.abs(pts[0][1] - pts[1][1]) > 1 || Math.abs(pts.at(-1)[1] - pts.at(-2)[1]) > 1) throw Error("a wire misses its pin");
            return [a[0].i, a[0].pins.indexOf(a[1]), b[0].i, b[0].pins.indexOf(b[1]), v.width, v.logic ? 1 : 0, [...new Set(v.names.filter(Boolean))].slice(0, 6).join(", "), pts.flat()];
        }),
    };
    if (out.edges.length !== view.edges.length) throw Error("wires lost");
    return out;
}

if (!isMainThread) {
    const ELK = createRequire(import.meta.url)(join(workerData.elk, "lib/elk.bundled.js"));
    const mod = JSON.parse(readFileSync(workerData.file)).modules[workerData.name];
    parentPort.postMessage(await layout(new ELK(), workerData.kind === "full" ? fullView(mod) : overview(mod)));
} else {
    const [file, statFile, elk, outFile] = process.argv.slice(2);
    const LIMIT = 60000;                           // ms for one drawing
    const mods = JSON.parse(readFileSync(file)).modules, stat = JSON.parse(readFileSync(statFile)).modules, data = {};
    const total = (t, seen = stat["\\" + t] || stat[t]) => {
        const r = [0, 0, 0, 0];
        for (const [c, n] of Object.entries(seen?.num_cells_by_type || {})) {
            const lutram = { RAM32M: 4, RAM64M: 4, RAM64X1S: 1, SRL16E: 1, SRLC32E: 1 }[c];
            const v = stat["\\" + c] || stat[c] ? total(c) : [/^(LUT\d|INV)$/.test(c) ? 1 : lutram || 0, /^FD[RSCP]E$/.test(c) ? 1 : 0, c === "RAMB36E1" ? 1 : c === "RAMB18E1" ? .5 : 0, c === "DSP48E1" ? 1 : 0];
            v.forEach((x, i) => r[i] += n * x);
        }
        return r;
    };
    const jobs = [];
    for (const [t, m] of Object.entries(mods)) {
        if (t[0] !== "$" && m.attributes?.blackbox || !Object.keys(m.cells).length) continue;
        const kids = {};
        for (const [n, c] of Object.entries(m.cells)) if (c.type[0] !== "$" || c.type.startsWith("$paramod")) {
            const key = n.replace(/\[\d+\]/g, "[*]") + "|" + short(c.type); kids[key] = (kids[key] || 0) + 1;
        }
        data[short(t)] = { cells: Object.keys(m.cells).length, use: total(t), kids: Object.entries(kids).map(([k, n]) => [...k.split("|"), n]) };
        for (const kind of ["full", "overview"]) jobs.push({ file, elk, name: t, kind, weight: Object.keys(m.cells).length * (kind === "full" ? 2 : 1) });
    }
    jobs.sort((a, b) => b.weight - a.weight);
    const run = job => new Promise(done => {
        const w = new Worker(fileURLToPath(import.meta.url), { workerData: job, resourceLimits: { maxOldGenerationSizeMb: 3000, stackSizeMb: 64 } });
        const t = setTimeout(() => { console.log(`${short(job.name)}: ${job.kind} view takes over a minute, left out`); w.terminate(); done(); }, LIMIT);
        w.on("message", v => { data[short(job.name)][job.kind] = v; clearTimeout(t); w.terminate(); done(); });
        w.on("error", e => { console.log(`${short(job.name)}: ${job.kind} view failed: ${e.message}`); process.exitCode = 1; clearTimeout(t); done(); });
    });
    await Promise.all(Array.from({ length: Math.min(4, availableParallelism()) }, async () => { while (jobs.length) await run(jobs.shift()); }));
    const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "schematic.html"), "utf8");
    writeFileSync(outFile, page.replace("/*DATA*/null", () => JSON.stringify(data).replace(/</g, "\\u003c")));
    for (const [n, d] of Object.entries(data)) console.log(`${n}: ${d.cells} cells` + (d.full ? `, ${d.full.edges.length} wires, ${d.full.count.open} undriven pins` : ""));
}
