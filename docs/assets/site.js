const selector = document.querySelector("#dataset");
const sections = Array.from(document.querySelectorAll(".dataset"));
function showDataset() {
  for (const section of sections) section.hidden = section.dataset.name !== selector.value;
}
if (selector && sections.length) {
  selector.disabled = false;
  selector.addEventListener("change", showDataset);
  showDataset();
}
