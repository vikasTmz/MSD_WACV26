"use strict";

const createCitation = (() => {
  // The site's BibTeX subset uses literal values (braces, quotes or numbers).
  function entries(source) {
    const papers = new Map();
    const header = /^\s*@(\w+)\s*[{(]\s*([^,\s]+)\s*,/gm;
    const field = /\s*,?\s*([\w-]+)\s*=\s*/y;
    const text = source.replace(/^\s*%.*$/gm, "");
    for (const match of text.matchAll(header)) {
      const [, type, key] = match;
      if (/^(comment|string|preamble)$/i.test(type)) continue;
      const paper = Object.create(null);
      field.lastIndex = match.index + match[0].length;
      let name;
      while ((name = field.exec(text))) {
        let i = field.lastIndex;
        const start = i;
        if (text[i] === "{") {
          let depth = 1;
          i++;
          while (depth && i < text.length) {
            const char = text[i++];
            if (char === "\\") i++;
            else if (char === "{") depth++;
            else if (char === "}") depth--;
          }
          if (depth) throw new Error("Unclosed field in " + key);
        } else if (text[i] === '"') {
          while (++i < text.length && text[i] !== '"') if (text[i] === "\\") i++;
          i++;
        } else {
          while (i < text.length && !/[\s,})]/.test(text[i])) i++;
        }
        paper[name[1].toLowerCase()] = text.slice(start,i)
          .replace(/^"|"$/g,"").replace(/[{}]/g,"").replace(/\s+/g," ").trim();
        field.lastIndex = i;
      }
      if (!paper.title || papers.has(key)) throw new Error("Missing title or duplicate key: " + key);
      paper.number = papers.size + 1;
      papers.set(key, paper);
    }
    if (!papers.size) throw new Error("Empty bibliography");
    return papers;
  }

  function render(papers) {
    const list = document.getElementById("reference-list");
    for (const [key, paper] of papers) {
      const item = document.createElement("li");
      item.id = "ref-" + key;
      item.tabIndex = -1;
      const title = document.createElement("cite");
      const url = paper.url || (paper.doi && "https://doi.org/" + paper.doi);
      if (/^https?:\/\//i.test(url)) {
        const link = document.createElement("a");
        link.href = url;
        link.textContent = paper.title;
        link.target = "_blank";
        link.rel = "noopener";
        title.append(link);
      } else title.textContent = paper.title;
      item.append(title);
      const authors = (paper.author || "").split(/\s+and\s+/i)
        .map(name => name.replace(/^([^,]+),\s*(.+)$/, "$2 $1")).join(", ");
      if (authors) item.append(authors + ". ");
      const venue = document.createElement("span");
      venue.className = "venue";
      venue.textContent = [paper.shortbooktitle || paper.booktitle || paper.journal, paper.year]
        .filter(Boolean).join(" ");
      item.append(venue);
      list.append(item);
    }
    // A direct fragment link may arrive before the asynchronous list exists.
    function highlight() {
      list.querySelector("[aria-current]")?.removeAttribute("aria-current");
      const target = document.getElementById(location.hash.slice(1));
      if (target && target.parentElement === list) {
        target.setAttribute("aria-current", "location");
        return target;
      }
    }
    window.addEventListener("hashchange", highlight);
    highlight()?.scrollIntoView();
  }

  async function load() {
    if (location.protocol !== "file:") {
      try {
        const response = await fetch("./reference.bib");
        if (!response.ok) throw new Error("HTTP " + response.status);
        return entries(await response.text());
      } catch (error) {
        console.warn("Using the offline bibliography", error);
      }
    }
    // file:// links may navigate instead of downloading. Keep the download
    // identical to the bibliography being displayed in offline mode.
    const file = new Blob([offlineBib], {type: "application/x-bibtex"});
    document.querySelector("#references a[download]").href = URL.createObjectURL(file);
    return entries(offlineBib);
  }

  const bibliography = load();
  bibliography.then(render);

  async function fill(link) {
    const key = link.dataset.cite;
    const paper = (await bibliography).get(key);
    if (!paper) {
      link.textContent = "[?]";
      console.warn("Unknown citation key", key);
      return;
    }
    link.href = "#ref-" + key;
    link.textContent = "[" + paper.number + "]";
    link.title = paper.title;
    link.setAttribute("aria-label", "Reference " + paper.number + ", " + paper.title);
  }

  document.querySelectorAll("a[data-cite]").forEach(fill);
  return key => {
    const link = document.createElement("a");
    link.dataset.cite = key;
    fill(link);
    return link;
  };
})();
