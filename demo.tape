Output demo.gif
Set FontSize 18
Set Width 900
Set Height 500
Set Theme "Dracula"
Set Padding 10

# Start with a clean prompt
Hide
Type "echo 'write something about AI' | prompt-improver --verbose"
Show
Sleep 500ms
Enter
Sleep 2s

# Show the verbose output
Sleep 1s

# Now a more practical example
Hide
Type "clear"
Enter
Sleep 500ms
Show

Type "# Let's improve a prompt for a coding task"
Sleep 1s
Enter
Sleep 500ms

Type "echo 'help me write a REST API' | prompt-improver --model gpt-3.5-turbo"
Sleep 1s
Enter
Sleep 3s

# Show the result
Sleep 1s
Type "# Bam! Instant prompt upgrade."
Sleep 2s
Enter

Hide
Type "exit"
Enter
