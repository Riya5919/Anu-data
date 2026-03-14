!pip install pulp
import pulp
import pandas as pd
# Create problem
model = pulp.LpProblem("Furniture_Production_Optimization",pulp.LpMaximize)
chairs = pulp.LpVariable('Chairs', lowBound=0, cat='Integer')
tables = pulp.LpVariable('Tables', lowBound=0, cat='Integer')
model += 45 * chairs + 80 * tables, "Total Profit"
model += 5 * chairs + 20 * tables <= 400
model += 10 * chairs + 15 * tables <= 450
model.solve()
print("Status:", pulp.LpStatus[model.status])
print("Optimal number of Chairs:", chairs.value())
print("Optimal number of Tables:", tables.value())
print("Maximum Profit: $", pulp.value(model.objective))
results = pd.DataFrame({
    "Product":["Chairs","Tables"],
    "Optimal Production":[chairs.value(), tables.value()]
})

print(results)
wood_used = 5*chairs.value() + 20*tables.value()
labor_used = 10*chairs.value() + 15*tables.value()

print("Wood Used:", wood_used)
print("Labor Used:", labor_used)
