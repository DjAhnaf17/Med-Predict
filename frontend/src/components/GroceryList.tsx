import { useState } from "react";
import { Download, ShoppingBasket } from "lucide-react";
import { displayQuantity, shoppingList } from "@/lib/meal-list";

export function GroceryList({ rows }: { rows: string[][] }) {
  const [people, setPeople] = useState(1);
  const [checked, check] = useState<string[]>([]);
  const items = shoppingList(rows, people);
  const groups = Map.groupBy(items, (item) => item.group);
  function download() {
    const lines = [
      "Med-Predict · Weekly shopping checklist",
      "Prepared amounts for " +
        people +
        " serving(s) per meal. Check recipes for raw ingredients.",
    ];
    for (const [group, entries] of groups) {
      lines.push("", group);
      for (const item of entries)
        lines.push(
          (checked.includes(item.key) ? "[x] " : "[ ] ") +
            item.name +
            " — " +
            displayQuantity(item.quantity, item.unit),
        );
    }
    const url = URL.createObjectURL(
      new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "weekly-shopping.txt";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <details className="surface grocery-list p-4">
      <summary className="font-semibold">
        Shopping checklist · {checked.length} of {items.length} ready
      </summary>
      <p className="my-3">
        Weekly totals use prepared portions. Check your recipes for raw
        ingredients. Changing servings updates only this list and clears its
        checkmarks.
      </p>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="flex items-center gap-2">
          <ShoppingBasket size={18} />
          Servings per meal
          <select
            className="border p-2"
            value={people}
            onChange={(e) => {
              setPeople(Number(e.target.value));
              check([]);
            }}
          >
            {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <button className="sub-action" onClick={download}>
          <Download size={16} />
          Download list
        </button>
      </div>
      {Array.from(groups, ([group, entries]) => (
        <fieldset key={group}>
          <legend>{group}</legend>
          {entries.map(({ key, name, quantity, unit }) => (
            <label key={key}>
              <input
                type="checkbox"
                checked={checked.includes(key)}
                onChange={(e) =>
                  check(
                    e.target.checked
                      ? [...checked, key]
                      : checked.filter((x) => x !== key),
                  )
                }
              />
              <span>{name}</span>
              <strong>{displayQuantity(quantity, unit)}</strong>
            </label>
          ))}
        </fieldset>
      ))}
    </details>
  );
}
