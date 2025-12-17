import matplotlib.pyplot as plt

class LivePlot:
    def __init__(self):
        self.rewards = []

        # Interaktiver Modus
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6,4))
        self.line, = self.ax.plot([], [], '-o', color='blue')
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Reward")
        self.ax.set_title("Pac-Man Training Progress")
        self.ax.grid(True)
        self.fig.show()
        self.fig.canvas.draw()
    
    def update(self, reward):
        self.rewards.append(reward)
        self.line.set_xdata(range(len(self.rewards)))
        self.line.set_ydata(self.rewards)
        self.ax.relim()               # Rescale axes
        self.ax.autoscale_view()
        self.fig.canvas.draw()        # Update figure
        self.fig.canvas.flush_events() # Force update
        plt.pause(0.1)




# import matplotlib.pyplot as plt

# class LivePlot:
#     def __init__(self):
#         self.rewards = []
#         plt.ion()
#         self.fig, self.ax = plt.subplots()
#         self.line, = self.ax.plot(self.rewards)

#     def update(self, reward):
#         self.rewards.append(reward)
#         self.line.set_ydata(self.rewards)
#         self.line.set_xdata(range(len(self.rewards)))
#         self.ax.relim()
#         self.ax.autoscale_view()
#         plt.draw()
#         plt.pause(0.001)