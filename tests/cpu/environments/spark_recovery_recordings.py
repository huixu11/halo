"""Real Spark material for the Spark recovery recorder tests, captured on the recording container: event-log lines of
recorded runs trimmed to the fields the metrics read, and exception texts cut after their first stack frames."""

# A skewed_aggregation run at 512m executor memory: a hot-key task runs out of heap in the map stage and in the
# result stage, the executor dies twice, a fetch fails and Spark aborts the job.
SKEWED_FAILURE_EVENTS = (
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "ExceptionFailure", "Class Name": "java.lang.OutOfMemoryError", "Description": "Java heap space"}, "Task Executor Metrics": {"JVMHeapMemory": 479461376}, "Task Metrics": {"Executor Run Time": 5119, "Peak Execution Memory": 0, "Result Size": 0, "JVM GC Time": 267, "Memory Bytes Spilled": 28376656, "Disk Bytes Spilled": 5326631, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerExecutorRemoved", "Executor ID": "0", "Removed Reason": "Command exited with code 52"}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "ExecutorLostFailure", "Loss Reason": "Command exited with code 52"}, "Task Executor Metrics": {"JVMHeapMemory": -1}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 472679952}, "Task Metrics": {"Executor Run Time": 6152, "Peak Execution Memory": 0, "Result Size": 2473, "JVM GC Time": 505, "Memory Bytes Spilled": 28376656, "Disk Bytes Spilled": 5335574, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 8598902}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 474400056}, "Task Metrics": {"Executor Run Time": 1227, "Peak Execution Memory": 0, "Result Size": 2301, "JVM GC Time": 66, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 8584250}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 490032536}, "Task Metrics": {"Executor Run Time": 3790, "Peak Execution Memory": 0, "Result Size": 2387, "JVM GC Time": 953, "Memory Bytes Spilled": 32570896, "Disk Bytes Spilled": 6300802, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 8588186}}}',
    '{"Event": "SparkListenerStageCompleted", "Stage Info": {"Stage ID": 0, "Stage Attempt ID": 0, "Number of Tasks": 16}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 2, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 274032032}, "Task Metrics": {"Executor Run Time": 824, "Peak Execution Memory": 0, "Result Size": 98297, "JVM GC Time": 52, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 2306823}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 2, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 500119736}, "Task Metrics": {"Executor Run Time": 2320, "Peak Execution Memory": 0, "Result Size": 769177, "JVM GC Time": 726, "Memory Bytes Spilled": 42007936, "Disk Bytes Spilled": 11735884, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 19075065}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 2, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "ExceptionFailure", "Class Name": "java.lang.OutOfMemoryError", "Description": "Java heap space"}, "Task Executor Metrics": {"JVMHeapMemory": 500119736}, "Task Metrics": {"Executor Run Time": 3533, "Peak Execution Memory": 0, "Result Size": 0, "JVM GC Time": 970, "Memory Bytes Spilled": 179593704, "Disk Bytes Spilled": 41008410, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 46805625}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 2, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "ExecutorLostFailure", "Loss Reason": "Command exited with code 52"}, "Task Executor Metrics": {"JVMHeapMemory": -1}}',
    '{"Event": "SparkListenerExecutorRemoved", "Executor ID": "1", "Removed Reason": "Command exited with code 52"}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 2, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "FetchFailed"}, "Task Executor Metrics": {"JVMHeapMemory": -1}}',
    '{"Event": "SparkListenerStageCompleted", "Stage Info": {"Stage ID": 2, "Stage Attempt ID": 0, "Number of Tasks": 5, "Failure Reason": "org.apache.spark.shuffle.MetadataFetchFailedException: Missing an output location for shuffle 0 partition 5"}}',
    '{"Event": "SparkListenerStageCompleted", "Stage Info": {"Stage ID": 1, "Stage Attempt ID": 1, "Number of Tasks": 16, "Failure Reason": "Job aborted due to stage failure: A shuffle map stage with indeterminate output was failed and retried."}}',
    '{"Event": "SparkListenerStageCompleted", "Stage Info": {"Stage ID": 2, "Stage Attempt ID": 0, "Number of Tasks": 5, "Failure Reason": "Job aborted due to stage failure: A shuffle map stage with indeterminate output was failed and retried."}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 1, "Stage Attempt ID": 1, "Task Type": "ShuffleMapTask", "Task End Reason": {"Reason": "TaskKilled", "Kill Reason": "Stage cancelled"}, "Task Executor Metrics": {"JVMHeapMemory": 0}, "Task Metrics": {"Executor Run Time": 25, "Peak Execution Memory": 0, "Result Size": 0, "JVM GC Time": 0, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
)

# A broadcast_join run whose products table was planned as a broadcast: the broadcast's collect outgrows
# spark.driver.maxResultSize and Spark kills the stage's last task.
BROADCAST_FAILURE_EVENTS = (
    '{"Event": "org.apache.spark.sql.execution.ui.SparkListenerSQLAdaptiveExecutionUpdate", "executionId": 0, "physicalPlanDescription": "== Physical Plan ==\\nAdaptiveSparkPlan (19)\\n+- == Current Plan ==\\n   HashAggregate (12)\\n   +- Exchange (11)\\n      +- HashAggregate (10)\\n         +- Project (9)\\n            +- BroadcastHashJoin Inner BuildRight (8)\\n               :- Project (3)\\n               :  +- Filter (2)\\n               :     +- Range (1)\\n               +- BroadcastQueryStage (7)\\n                  +- BroadcastExchange (6)\\n                     +- * Project (5)\\n                        +- * Range (4)\\n+- == Initial Plan ==\\n   HashAggregate (18)\\n   +- Exchange (17)\\n      +- HashAggregate (16)\\n         +- Project (15)\\n            +- BroadcastHashJoin Inner BuildRight (14)"}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 239238072}, "Task Metrics": {"Executor Run Time": 1083, "Peak Execution Memory": 0, "Result Size": 38476967, "JVM GC Time": 51, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 748700960}, "Task Metrics": {"Executor Run Time": 900, "Peak Execution Memory": 0, "Result Size": 38477789, "JVM GC Time": 9, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "Success"}, "Task Executor Metrics": {"JVMHeapMemory": 641623880}, "Task Metrics": {"Executor Run Time": 617, "Peak Execution Memory": 0, "Result Size": 38476826, "JVM GC Time": 6, "Memory Bytes Spilled": 0, "Disk Bytes Spilled": 0, "Shuffle Read Metrics": {"Remote Bytes Read": 0, "Local Bytes Read": 0}, "Shuffle Write Metrics": {"Shuffle Bytes Written": 0}}}',
    '{"Event": "SparkListenerStageCompleted", "Stage Info": {"Stage ID": 0, "Stage Attempt ID": 0, "Number of Tasks": 32, "Failure Reason": "Job aborted due to stage failure: Total size of serialized results of 28 tasks (1027.5 MiB) is bigger than spark.driver.maxResultSize (1024.0 MiB)"}}',
    '{"Event": "SparkListenerTaskEnd", "Stage ID": 0, "Stage Attempt ID": 0, "Task Type": "ResultTask", "Task End Reason": {"Reason": "TaskKilled", "Kill Reason": "Tasks result size has exceeded maxResultSize"}, "Task Executor Metrics": {"JVMHeapMemory": -1}}',
)

# The final plan of a broadcast_join run that sort-merge joined, its exchanges cut, above another run's initial plan.
SORT_MERGE_OVER_BROADCAST_PLAN = (
    "== Physical Plan ==\nAdaptiveSparkPlan (31)\n+- == Final Plan ==\n   ResultQueryStage (21)\n"
    "   +- * HashAggregate (20)\n      +- AQEShuffleRead (19), coalesced\n         +- ShuffleQueryStage (18)\n"
    "            +- Exchange (17)\n               +- * HashAggregate (16)\n                  +- * Project (15)\n"
    "                     +- * SortMergeJoin Inner (14)\n+- == Initial Plan ==\n   HashAggregate (18)\n"
    "   +- Exchange (17)\n      +- HashAggregate (16)\n         +- Project (15)\n"
    "            +- BroadcastHashJoin Inner BuildRight (14)"
)

EXECUTOR_LOST_TEXT = (
    "org.apache.spark.SparkException: Job aborted due to stage failure: Task 1 in stage 2.0 failed 2 times, most "
    "recent failure: Lost task 1.1 in stage 2.0 (TID 21) (127.0.0.1 executor 0): ExecutorLostFailure (executor 0 "
    "exited caused by one of the running tasks) Reason: Command exited with code 52\n"
    "Driver stacktrace:\n"
    "\tat org.apache.spark.scheduler.DAGScheduler.$anonfun$abortStage$3(DAGScheduler.scala:4568)\n"
    "\tat scala.Option.getOrElse(Option.scala:201)\n"
)
FETCH_FAILED_TEXT = (
    "org.apache.spark.SparkException: Job aborted due to stage failure: ResultStage 2 (collect at "
    "/tmp/probe/script.py:109) has failed the maximum allowable number of times: 2. Most recent failure reason: "
    "org.apache.spark.shuffle.MetadataFetchFailedException: Missing an output location for shuffle 0 partition 0\n"
    "\tat org.apache.spark.MapOutputTracker$.validateStatus(MapOutputTracker.scala:1983)\n"
    "\tat java.base/java.lang.Thread.run(Thread.java:840)\n"
    "\n"
    "\tat org.apache.spark.scheduler.DAGScheduler.$anonfun$abortStage$3(DAGScheduler.scala:4568)\n"
)
EXECUTOR_OOM_TEXT = (
    "org.apache.spark.SparkException: Job aborted due to stage failure: Task 7 in stage 0.0 failed 2 times, most "
    "recent failure: Lost task 7.1 in stage 0.0 (TID 11) (127.0.0.1 executor 1): java.lang.OutOfMemoryError: Java "
    "heap space\n"
    "\tat org.apache.spark.sql.catalyst.expressions.codegen.BufferHolder.grow(BufferHolder.java:85)\n"
    "Caused by: java.lang.OutOfMemoryError: Java heap space\n"
    "\tat org.apache.spark.sql.catalyst.expressions.codegen.BufferHolder.grow(BufferHolder.java:85)\n"
)
RESULT_SIZE_TEXT = (
    "org.apache.spark.SparkException: Job aborted due to stage failure: Total size of serialized results of 5 tasks "
    "(77.9 MiB) is bigger than spark.driver.maxResultSize (64.0 MiB)\n"
    "\tat org.apache.spark.scheduler.DAGScheduler.$anonfun$abortStage$3(DAGScheduler.scala:4568)\n"
)
# The exception of the run BROADCAST_FAILURE_EVENTS trims.
BROADCAST_RESULT_SIZE_TEXT = (
    "org.apache.spark.SparkException: Job aborted due to stage failure: Total size of serialized results of 28 tasks "
    "(1027.5 MiB) is bigger than spark.driver.maxResultSize (1024.0 MiB)\n"
    "\tat org.apache.spark.scheduler.DAGScheduler.$anonfun$abortStage$3(DAGScheduler.scala:4568)\n"
)
