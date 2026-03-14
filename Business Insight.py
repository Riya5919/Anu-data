#Optional Visualization
import matplotlib.pyplot as plt

products = ['Chairs','Tables']
values = [chairs.value(), tables.value()]

plt.bar(products,values)
plt.title("Optimal Production Plan")
plt.ylabel("Units")
plt.show()