// Portions refer to the prepared menu. Never infer raw ingredient weights
// or unpack a mixed dish without a recipe.
function group(food: string) {
  if (
    /apple|guava|papaya|orange|pear|banana|melon|carrot|beans and|cabbage|okra|spinach|tomato|cucumber|cauliflower|vegetables|peas$/.test(
      food,
    ) &&
    !/split|black-eyed|chick|chutney/.test(food)
  )
    return "Fruit & vegetables";
  if (/chicken|fish|eggs|paneer|tofu|milk/.test(food))
    return "Protein & dairy alternatives";
  if (
    /seeds|dal\b|beans|chana|chickpeas|peas|rajma|lentils|sprouts|gram|hummus/.test(
      food,
    )
  )
    return "Pulses, seeds & spreads";
  return "Grains & prepared dishes";
}
const fractions: Record<string, number> = { "¼": 0.25, "½": 0.5, "¾": 0.75 };
export function shoppingList(rows: string[][], servings: number) {
  const items = new Map<
    string,
    { name: string; unit: string; quantity: number; group: string }
  >();
  for (const row of rows) {
    for (const entry of row.slice(2).flatMap((meal) => meal.split(" + "))) {
      const match = entry.match(/^(\d+|[¼½¾]) (?:(cup|tbsp|g) )?(.+)$/);
      const name = match?.[3] ?? entry;
      const unit = match?.[2] ?? (match ? "" : "portion");
      const quantity = match ? (fractions[match[1]] ?? Number(match[1])) : 1;
      const key = unit + "|" + name;
      const item = items.get(key) ?? {
        name,
        unit,
        quantity: 0,
        group: group(name),
      };
      item.quantity += quantity * servings;
      items.set(key, item);
    }
  }
  return Array.from(items, ([key, item]) => ({ key, ...item })).sort(
    (a, b) => a.group.localeCompare(b.group) || a.name.localeCompare(b.name),
  );
}
export function displayQuantity(quantity: number, unit: string) {
  return [
    quantity,
    unit === "cup" && quantity !== 1
      ? "cups"
      : unit === "portion" && quantity !== 1
        ? "portions"
        : unit,
  ]
    .filter(Boolean)
    .join(" ");
}
