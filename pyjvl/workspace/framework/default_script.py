def run(self):
    for tool in self.tools:
        if tool.enabled:
            tool.run()
