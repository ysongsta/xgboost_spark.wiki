https://blog.csdn.net/qq_36329973/article/details/105868413


distributed XGBoost 
At the beginning of the design of XGBoost, a distributed implementation was considered. One of the most important problems of the tree model is the determination of the split point. In a stand-alone environment, XGBoost loads all the data into the memory. The features have been sorted according to the value. An algorithm called "exact greedy algorithm" is used, and the linear scan is performed. , You can quickly find the best split point; but in a distributed environment, data is distributed across nodes. In this case, it is not easy to find the best split point. XGBoost provides an approximate algorithm to To solve this problem, the core of the approximation algorithm is to provide a set of candidate segmentation points according to the distribution of features. As for how to ensure the validity and theoretical completeness of the candidate segmentation set, it is beyond the scope of this article. Interested readers can refer to Literature [2].

In a distributed environment, multiple nodes work together, and the result uses the Allreduce mechanism to synchronize. Xgboost relies on dmlc/rabit to complete this work.

rabit: a fault-tolerant Allreduce library

Allreduce is a main function provided by MPI, but MPI is generally not particularly popular. One of the reasons is that it is not fault-tolerant. However, if the redundant interfaces of MPI are cut off, only Allreduce and Broadcast are retained, and fault-tolerant support is much simpler. The reason is that Allreduce has a very good property, each node finally gets the same result, which means that we can make some nodes remember the result. When a node hangs and restarts, you can directly ask for the result from the node that is still alive.

 

Fault tolerance process:

1. Node1 hangs between the first and second allreduce after the second checkpoint

2. When Node1 restarts, it will call LoadCheckPoint so that it can get the most recent CheckPoint from other nodes

3. Node1 runs from the current CheckPoint and performs the first Allreduce. At this time, other nodes already know the result and tell Node1 the result

4. When Node1 executes to the second Allreduce, then everyone is fully synchronized

With the Allreduce fault tolerance mechanism and approximate algorithm to determine the split point, the XGBoost algorithm can run on many known clusters, such as MPI, Yarn...

 

Two XGBoost on Spark
As spark and other JVM platform-based big data processing systems are more and more widely used, XGBoost launched XGBoost4J (XGBoost for JVM Platform) XGBoost4J Code Examples   based on spark/Flink in April 2016.

The core of XGBoost4J is the same as XGBoost. The distributed implementation still uses rabit Allreduce, but it abstracts a set of Java/Scala interfaces for use on the spark platform.
 

The feature processing and parameter selection of XGBoost-spark are basically the same as the stand-alone version. There are several issues that need to be paid attention to in a distributed environment:

1. The numWorker parameter should be set to be consistent with the number of executors, and executor-cores is set to 1 (the most optimal configuration considered by the author)

2. In the process of training, the memory occupied by each partition should be limited to less than 1/3 of the executor-memory, because in addition to the memory that the original training samples need to reside, xgboost applies for each thread in order to increase the speed. Additional memory, and these memory is not managed by the JVM

3. For resources that need to be shared on cluster machines, such as dictionaries/library files, etc., spark provides a mechanism similar to hadoop distribute cached to meet the needs

 

Three actual use of XGBoost-spark
1 Add dependency
scala:2.11.8 ,  jdk:1.8, xgboost:0.81, spark:2.3

    <dependencies>
 
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j</artifactId>
            <version>0.81</version>
        </dependency>
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j-example</artifactId>
            <version>0.81</version>
        </dependency>
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j-spark</artifactId>
            <version>0.81</version>
        </dependency>
 
    </dependencies>
 

2. xgboost scala code
package xgboost
 
 
import ml.dmlc.xgboost4j.scala.spark.XGBoostClassifier
 
import org.apache.log4j.{Level, Logger}
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import scala.collection.mutable.ArrayBuffer
 
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.DataFrame
 
object SparkTraining {
 
  def processData(df_data: DataFrame): DataFrame = {
    var columns = df_data.columns.clone()
    var feature_columns = new ArrayBuffer[String]()
    for (i <- 1 until columns.length) {
      feature_columns += columns(i)
    }
 
    val stringIndexer = new StringIndexer()
      .setInputCol("_c0")
      .setOutputCol("class")
      .fit(df_data)
 
    val labelTransformed = stringIndexer.transform(df_data).drop("_c0")
 
    val train_vectorAssembler = new VectorAssembler()
      .setInputCols(feature_columns.toArray)
      .setOutputCol("features")
 
    val xgbData = train_vectorAssembler.transform(labelTransformed).select("features", "class")
 
    return xgbData
  }
 
  def main(args: Array[String]): Unit = {
 
    Logger.getLogger("org.apache.spark").setLevel(Level.ERROR)
    val spark = SparkSession.builder()
      //.master("local")
      .appName("xgboost_spark_demo")
      //      .config("spark.memory.fraction", 0.3)
      //      .config("spark.shuffle.memoryFraction", 0.5)
      .getOrCreate()
 
    //step 1: 读取 CSV 数据
    val df_train = spark.read.format("com.databricks.spark.csv")
      .option("header", "false")
      .option("inferSchema", true.toString)
      .load("/Users/pboc_train.csv")
 
 
    //step 2: 处理CSV 数据
    var xgbTrain = processData(df_train)
 
 
    val df_test = spark.read.format("com.databricks.spark.csv")
      .option("header", "false")
      .option("inferSchema", true.toString)
      .load("/Users/pboc_test.csv")
 
    var xgbTest = processData(df_test)
 
    val xgbParam = Map("eta" -> 0.1f,
      "objective" -> "binary:logistic",
      "num_round" -> 100,
      "num_workers" -> 4
    )
    val xgbClassifier = new XGBoostClassifier(xgbParam)
      .setEvalMetric("auc")
      .setMaxDepth(5)
      .setFeaturesCol("features")
      .setLabelCol("class")
 
    println("Start Trainning ......")
    val xgbClassificationModel = xgbClassifier.fit(xgbTrain)
    println("End Trainning ......")
 
    println("Predicting ...")
    val results = xgbClassificationModel.transform(xgbTest)
    results.show()
  }
}
 

3. Package and submit spark task
Use maven to package into xgboostDemo.jar

spark-submit --master yarn --deploy-mode client  --num-executors 3 --executor-cores 10  --executor-memory 20G --driver-memory 5G  --queue demo_dm  --class xgboost.SparkTraining  xgboostDemo.jar






 

Four combination of XGBoost and LR
The idea of ​​combining XGBoost+LR comes from the research paper of facebook [5], using tree model to do feature selection, and finally using LR to output CTR score, making full use of the advantages of the two models. Practice has proved that XGBoost+LR offline evaluation and Online AB is better than XGBoost alone. In addition to the benefits brought by the solution provided in the paper, we have also brought this stacking idea into play, and the LR layer is separately extracted from the project. This has the following advantages:

1. For some discontinuous features similar to ID, the LR layer can be used alone to carry

2. In fact, many powerful feature extraction models can be used as input to the LR layer with a little processing. If handled properly, LR is still very powerful.

3. By combining different feature sources in the LR layer, it is convenient to combine "portrait" and "generalization", similar to the idea of ​​deep and wide

4. The advantages of LR itself are suitable for large-scale parallelism, mature online learning algorithms, and so on.


.spark版本和xgboost4j-spark版本对应关系（很重要，不然各种奇怪的错误）

spark版本	xgboost4j-spark版本
2.1	0.72
2.3+	0.72 ~ 0.90
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
0.前言
XGBoost4J-Spark能够让我们在Spark上玩XGBoost，对于海量数据来说应该是很有用的。这篇文章主要介绍了将其官网提供的Demo部署在Linux上运行的全过程。通过此Demo在Spark上用XGBoost完成iris数据集的多分类任务。

此次选用的是最新的稳定版XGBoost4J-Spark 1.0.0，之前0.81版本的Windows部署可以参考这里。不过其实都是互通的，两边都看看也无妨。我这里会将我选择、填坑时的思路全部记录下来，需要注意的地方我会用这样进行标注，以供你参考，(●´З｀●)。

1.确认版本
作为最基础的demo，要考虑的版本包括：

XGBoost4J-Spark
Scala
Spark
Python
Hadoop
Java
在安装之前一定要根据自己的配置选择合适的版本，确保两两之间版本契合，否则后面会报一堆错。我选择的版本如下：

模块	版本号
XGBoost4J-Spark	1.0.0
Scala	2.11.8
Spark	2.4.5
Python	3.5.2
Hadoop	2.6
Java	1.8.0
具体考量如下：首先是选择了当前的最新稳定版——1.0.0的XGBoost4J-Spark，然后在它的官网文档里发现0.9之后的版本仅支持Spark2.4+了，具体原因摘抄在下面：

XGBoost4J-Spark now requires Apache Spark 2.4+. Latest versions of XGBoost4J-Spark uses facilities of org.apache.spark.ml.param.shared extensively to provide for a tight integration with Spark MLLIB framework, and these facilities are not fully available on earlier versions of Spark.

但我Spark是卑微的2.2.0，只能重新装一个高版本了。然后选择了Spark 2.4.5 Prebuild for Apache Hadoop 2.6。这里Hadoop的版本2.6.0就确定好了，好在Hadoop和Spark互通这块网上排坑指南比较多，在实际操作时这块也没出问题，甚至我用的是hadoop-2.6.0-cdh5.7.0也没啥问题，好评。然后这里有个点请注意一下，在Spark下载界面有这么一段话：

Note that, Spark is pre-built with Scala 2.11 except version 2.4.2, which is pre-built with Scala 2.12.

所以对于Spark 2.4.5来说，给咱们的jars是基于Scala 2.11的（当然你也可以选择 Pre-built with Scala 2.12 and user-provided Apache Hadoop这个版本，然而我试了一下发现在spark-submit这个版本的时候坑太多了，比起填这个坑还是转Scala2.11简单点，遂弃之）。
于是Scala的大版本也确定好了，在选择Scala的时候小心每个小版本里也有很多更迭，导致一些方法找不到，最后在尝试过很多小版本后敲定了Scala 2.11.8，至少在这个Demo里没有表现出特别的问题。
另外提一嘴Python，版本需要2.7+，尽量就Python 3+就完事了，不然会在训练的时候报错ImportError: No module named argparse，从而导致出现XGBoostError: XGBoostModel training failed这种诡异的错误。
JDK就是1.8.0，没啥好说的，也没出问题，就写在这以防有老哥要看。

2.Maven配置
要注意各个版本的一一对应，要查包的对应版本的话请在MvnRepository里查找关键字。
这里直接放整体的pom.xml：

<project xmlns="http://maven.apache.org/POM/4.0.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/maven-v4_0_0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.taipark.xgboost</groupId>
  <artifactId>sonarAnalysis</artifactId>
  <version>1.0</version>
  <inceptionYear>2008</inceptionYear>
  <properties>
    <scala.version>2.11.8</scala.version>
  </properties>

  <repositories>
    <repository>
      <id>scala-tools.org</id>
      <name>Scala-Tools Maven2 Repository</name>
      <url>http://scala-tools.org/repo-releases</url>
    </repository>
  </repositories>

  <pluginRepositories>
    <pluginRepository>
      <id>scala-tools.org</id>
      <name>Scala-Tools Maven2 Repository</name>
      <url>http://scala-tools.org/repo-releases</url>
    </pluginRepository>
  </pluginRepositories>

  <dependencies>
    <dependency>
      <groupId>org.scala-lang</groupId>
      <artifactId>scala-library</artifactId>
      <version>${scala.version}</version>
    </dependency>
    <dependency>
      <groupId>ml.dmlc</groupId>
      <artifactId>xgboost4j-spark_2.11</artifactId>
      <version>1.0.0</version>
    </dependency>
    <dependency>
      <groupId>org.apache.spark</groupId>
      <artifactId>spark-sql_2.11</artifactId>
      <version>2.4.5</version>
    </dependency>
    <dependency>
      <groupId>org.apache.spark</groupId>
      <artifactId>spark-mllib_2.11</artifactId>
      <version>2.4.5</version>
    </dependency>
  </dependencies>

  <build>
    <sourceDirectory>src/main/scala</sourceDirectory>
    <testSourceDirectory>src/test/scala</testSourceDirectory>
    <plugins>
      <plugin>
        <groupId>org.scala-tools</groupId>
        <artifactId>maven-scala-plugin</artifactId>
        <executions>
          <execution>
            <goals>
              <goal>compile</goal>
              <goal>testCompile</goal>
            </goals>
          </execution>
        </executions>
        <configuration>
          <scalaVersion>${scala.version}</scalaVersion>
          <args>
            <arg>-target:jvm-1.5</arg>
          </args>
        </configuration>
      </plugin>
      <plugin>
        <groupId>org.apache.maven.plugins</groupId>
        <artifactId>maven-eclipse-plugin</artifactId>
        <configuration>
          <downloadSources>true</downloadSources>
          <buildcommands>
            <buildcommand>ch.epfl.lamp.sdt.core.scalabuilder</buildcommand>
          </buildcommands>
          <additionalProjectnatures>
            <projectnature>ch.epfl.lamp.sdt.core.scalanature</projectnature>
          </additionalProjectnatures>
          <classpathContainers>
            <classpathContainer>org.eclipse.jdt.launching.JRE_CONTAINER</classpathContainer>
            <classpathContainer>ch.epfl.lamp.sdt.launching.SCALA_CONTAINER</classpathContainer>
          </classpathContainers>
        </configuration>
      </plugin>
    </plugins>
  </build>
  <reporting>
    <plugins>
      <plugin>
        <groupId>org.scala-tools</groupId>
        <artifactId>maven-scala-plugin</artifactId>
        <configuration>
          <scalaVersion>${scala.version}</scalaVersion>
        </configuration>
      </plugin>
    </plugins>
  </reporting>
</project>
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
26
27
28
29
30
31
32
33
34
35
36
37
38
39
40
41
42
43
44
45
46
47
48
49
50
51
52
53
54
55
56
57
58
59
60
61
62
63
64
65
66
67
68
69
70
71
72
73
74
75
76
77
78
79
80
81
82
83
84
85
86
87
88
89
90
91
92
93
94
95
96
97
98
99
100
101
102
3.代码
配置好之后就要开始写代码了，代码在xgboost的文档里说的其实还是蛮清楚的，这里把完整的能运行的代码放出来理解一下：
注：代码是用Scala编写的。
首先是import：

import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.types.{DoubleType, StringType, StructField, StructType}
import ml.dmlc.xgboost4j.scala.spark.XGBoostClassifier
1
2
3
4
创建SparkSession：

    val spark = SparkSession.builder().getOrCreate()
1
根据数据集设置Schema：

	val schema = new StructType(Array(
	      StructField("sepal length", DoubleType, true),
	      StructField("sepal width", DoubleType, true),
	      StructField("petal length", DoubleType, true),
	      StructField("petal width", DoubleType, true),
	      StructField("class", StringType, true)
	    ))
1
2
3
4
5
6
7
导入数据，使其与Schema一一对应，这里注意数据在转为csv的时候不要使用UTF-8之类的编码，而是使用Windows默认编码，不然会导致XGBoost识别分类数量错误从而报有关num_class的错误：

    val dataPath = args(0)
    val rawInput = spark.read.schema(schema).csv(dataPath)

这里的class列是用String表示的，我们要将其转化为Double类型，可以使用StringIndexer来转换：

   val stringIndexer = new StringIndexer()
      .setInputCol("class")
      .setOutputCol("classIndex")
      .fit(rawInput)
   val labelTransformed = stringIndexer.transform(rawInput).drop("class")

将转换后的列classIndex替换之前的列class：

    val vectorAssembler = new VectorAssembler()
      .setInputCols(Array("sepal length","sepal width","petal length","petal width"))
      .setOutputCol("features")
    val xgbInput = vectorAssembler.transform(labelTransformed)
      .select("features","classIndex")

将数据八二分为训练集与测试集：

    val splitXgbInput = xgbInput.randomSplit(Array(0.8, 0.2))
    val trainXgbInput = splitXgbInput(0)
    val testXgbInput = splitXgbInput(1)

设置XGBoost的参数，需要特别注意的是num_workers的值需要小于等于之后传进spark-submit的master的值，即XGBoost用到的线程要小于Spark启的线程：

	val xgbParam = Map(
	      "eta" -> 0.1f,
	      "max_depth" -> 2,
	      "objective" -> "multi:softprob",
	      "num_class" -> 3,
	      "num_round" -> 100,
	      "num_workers" -> 2
	    )

创建XGBoost函数，并且展示了另一种设置参数的方法，这里需要注意只要你是用分布式进行训练，那么setTreeMethod(“approx”)是一定要设置的，不然最后在训练的时候JVM会报Core dump written：

    //创建xgb函数，指定特征向量与标签
    val xgbClassifier = new XGBoostClassifier(xgbParam)
      .setFeaturesCol("features")
      .setLabelCol("classIndex")
    xgbClassifier.setMaxDepth(2)
    xgbClassifier.setTreeMethod("approx")

参数设置完毕，开始训练：

	val xgbClassificationModel = xgbClassifier.fit(trainXgbInput)
1
进行预测：

	val result = xgbClassificationModel.transform(testXgbInput)
1
展示并停止：

	result.show(1000)

    spark.stop()

最后再放一个完整的代码：

package com.taipark.xgboost

import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.types.{DoubleType, StringType, StructField, StructType}
import ml.dmlc.xgboost4j.scala.spark.XGBoostClassifier

object IrisAnalysis {
  def main(args: Array[String]): Unit = {
    //创建SparkSession
    val spark = SparkSession.builder()
      .getOrCreate()

    //设置schema
    val schema = new StructType(Array(
      StructField("sepal length", DoubleType, true),
      StructField("sepal width", DoubleType, true),
      StructField("petal length", DoubleType, true),
      StructField("petal width", DoubleType, true),
      StructField("class", StringType, true)
    ))

    //导入数据
    val dataPath = args(0)
    val rawInput = spark.read.schema(schema).csv(dataPath)

    //将class由string转为double
    val stringIndexer = new StringIndexer()
      .setInputCol("class")
      .setOutputCol("classIndex")
      .fit(rawInput)
    val labelTransformed = stringIndexer.transform(rawInput).drop("class")

    //拼合组成整体数据集
    val vectorAssembler = new VectorAssembler()
      .setInputCols(Array("sepal length","sepal width","petal length","petal width"))
      .setOutputCol("features")
    val xgbInput = vectorAssembler.transform(labelTransformed)
      .select("features","classIndex")

    //将数据切分为训练集与测试集
    val splitXgbInput = xgbInput.randomSplit(Array(0.8, 0.2))
    val trainXgbInput = splitXgbInput(0)
    val testXgbInput = splitXgbInput(1)

    //设置xgb参数
    val xgbParam = Map(
      "eta" -> 0.1f,
      "max_depth" -> 2,
      "objective" -> "multi:softprob",
      "num_class" -> 3,
      "num_round" -> 100,
      "num_workers" -> 2
    )

    //创建xgb函数，指定特征向量与标签
    val xgbClassifier = new XGBoostClassifier(xgbParam)
      .setFeaturesCol("features")
      .setLabelCol("classIndex")
    xgbClassifier.setMaxDepth(2)
    xgbClassifier.setTreeMethod("approx")

    //开始训练
    val xgbClassificationModel = xgbClassifier.fit(trainXgbInput)

    //预测
    val result = xgbClassificationModel.transform(testXgbInput)

    //展示
    result.show(1000)

    spark.stop()
  }
 
4.运行
打包后上传Linux服务器，需要一并上传的内容包括：

数据集.csv
打包好的jar包
xgboost4j_2.11-1.0.0.jar
xgboost4j-spark_2.11-1.0.0.jar
后面两个jar包需要单独上传上去，这两个文件应该在Maven的仓库里，可以用IDEA找，或者用Everything直接在Windows里找。

首先需要将数据集放在HDFS里，然后运行spark-submit：

./spark-submit \
--master local[2] \
--class com.taipark.xgboost.IrisAnalysis \
--jars /home/hadoop/lib/xgboost4j-spark_2.11-1.0.0.jar,/home/hadoop/lib/xgboost4j_2.11-1.0.0.jar \
 /home/hadoop/lib/sonarAnalysis-1.0.jar hdfs://hadoop000:8020/tai/iris.csv
1
2
3
4
5
其中传入的第一个local[2]的2要大于等于之前设置的num_workers，这个之前说过了。其他的根据你自己放的位置引就可以了。
最后给个跑出来的结果：


5.评价
用AUC来对模型进行评价，在预测和展示之后、spark.stop()之前加入如下代码段即可：

    //评价
    val scoreAndLabels = result.select(xgbClassificationModel.getPredictionCol,xgbClassificationModel.getLabelCol)
        .rdd.map{case Row(score: Double,lable: Double) => (score,lable)}
    val metric = new BinaryClassificationMetrics(scoreAndLabels)
    val auc = metric.areaUnderROC()
    println("auc:" + auc) 


一 XGBoost分布式概述
在XGBoost设计之初，就考虑了分布式的实现。树模型最重要的一个问题即是分割点的确定，XGBoost在单机的环境中，数据全部load进内存，feature已经按照值的大小排好序，采用一个叫做“exact greedy algorithm”算法，经过线性扫描，就可以快速的找到最佳的分割点；但是在分布式环境中，数据分布在各个节点，这种情况下，要找到最佳的分割点是很不容易的，XGBoost提供了一个近似算法来解决这个问题，近似算法的核心在于根据特征的分布来提供一组候选的分割点，至于如何保证候选分割集的有效性和理论上的完备性，不在本文的讨论范围，有兴趣的读者可以参考文献[2]。

分布式环境中，多个节点共同工作，结果采用Allreduce的机制来同步，xgboost依赖dmlc/rabit来完成这个工作

rabit：可容错的Allreduce库

Allreduce是MPI提供的一个主要功能，但是MPI一般不是特别受到广泛欢迎，原因之一就是它本身不容错，但如果砍掉MPI的多余接口，只保留Allreduce和Broadcast，支持容错则简单很多。原因是Allreduce有一个很好的性质，每一个节点最后拿到的是一样的结果，这意味着我们可以让一些节点记住结果。当有节点挂掉重启的时候，可以直接向还活着的节点索要结果就可以了。

 

容错过程：

1、Node1在第二个checkpoint之后的第一次和第二次allreduce中间挂了

2、当Node1重启，它会调用LoadCheckPoint，这样可以从其他节点得到最近的一次CheckPoint

3、Node1从当前的CheckPoint开始跑，并进行第一次Allreduce,这时其他节点已经知道了结果并把结果告诉Node1

4、当Node1执行到第二个Allreduce，这时大家就已经完全同步上了

有了Allreduce容错机制和近似算法确定分割点，XGBoost算法可以运行在很多已知的集群上，如MPI,Yarn...

 

二 XGBoost on Spark
由于spark等基于JVM平台的大数据处理系统应用越来越广泛，2016.4月 XGBoost推出了基于spark/Flink的XGBoost4J(XGBoost for JVM Platform) XGBoost4J Code Examples  

XGBoost4J的核心与XGBoost一样，分布式实现仍然采用rabit Allreduce，但是抽象了一套Java/Scala接口，供spark平台使用。
 

XGBoost-spark 特征处理和参数选择与单机版本基本一致，在分布式环境中需要注意的几个问题：

1、numWorker参数应该与executor数量设置一致，executor-cores设置为1(笔者认为的最优化的配置)

2、在train的过程中，每个partition占用的内存最好限制在executor-memory的1/3以内，因为除了本来训练样本需要驻留的内存外，xgboost为了速度的提升，为每个线程申请了额外的内存，并且这些内存是JVM所管理不到的

3、对于需要在集群机器上共享的资源，比如字典/库文件等，spark提供了一套类似于hadoop distribute cached的机制来满足需求

 

三 XGBoost-spark 实际使用
1 添加依赖
scala:2.11.8 ,  jdk:1.8, xgboost:0.81, spark:2.3

    <dependencies>
 
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j</artifactId>
            <version>0.81</version>
        </dependency>
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j-example</artifactId>
            <version>0.81</version>
        </dependency>
        <dependency>
            <groupId>ml.dmlc</groupId>
            <artifactId>xgboost4j-spark</artifactId>
            <version>0.81</version>
        </dependency>
 
    </dependencies>
 

2. xgboost scala 代码
package xgboost
 
 
import ml.dmlc.xgboost4j.scala.spark.XGBoostClassifier
 
import org.apache.log4j.{Level, Logger}
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import scala.collection.mutable.ArrayBuffer
 
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.DataFrame
 
object SparkTraining {
 
  def processData(df_data: DataFrame): DataFrame = {
    var columns = df_data.columns.clone()
    var feature_columns = new ArrayBuffer[String]()
    for (i <- 1 until columns.length) {
      feature_columns += columns(i)
    }
 
    val stringIndexer = new StringIndexer()
      .setInputCol("_c0")
      .setOutputCol("class")
      .fit(df_data)
 
    val labelTransformed = stringIndexer.transform(df_data).drop("_c0")
 
    val train_vectorAssembler = new VectorAssembler()
      .setInputCols(feature_columns.toArray)
      .setOutputCol("features")
 
    val xgbData = train_vectorAssembler.transform(labelTransformed).select("features", "class")
 
    return xgbData
  }
 
  def main(args: Array[String]): Unit = {
 
    Logger.getLogger("org.apache.spark").setLevel(Level.ERROR)
    val spark = SparkSession.builder()
      //.master("local")
      .appName("xgboost_spark_demo")
      //      .config("spark.memory.fraction", 0.3)
      //      .config("spark.shuffle.memoryFraction", 0.5)
      .getOrCreate()
 
    //step 1: 读取 CSV 数据
    val df_train = spark.read.format("com.databricks.spark.csv")
      .option("header", "false")
      .option("inferSchema", true.toString)
      .load("/Users/pboc_train.csv")
 
 
    //step 2: 处理CSV 数据
    var xgbTrain = processData(df_train)
 
 
    val df_test = spark.read.format("com.databricks.spark.csv")
      .option("header", "false")
      .option("inferSchema", true.toString)
      .load("/Users/pboc_test.csv")
 
    var xgbTest = processData(df_test)
 
    val xgbParam = Map("eta" -> 0.1f,
      "objective" -> "binary:logistic",
      "num_round" -> 100,
      "num_workers" -> 4
    )
    val xgbClassifier = new XGBoostClassifier(xgbParam)
      .setEvalMetric("auc")
      .setMaxDepth(5)
      .setFeaturesCol("features")
      .setLabelCol("class")
 
    println("Start Trainning ......")
    val xgbClassificationModel = xgbClassifier.fit(xgbTrain)
    println("End Trainning ......")
 
    println("Predicting ...")
    val results = xgbClassificationModel.transform(xgbTest)
    results.show()
  }
}
 

3. 打包并提交spark任务
使用maven 打包成 xgboostDemo.jar

spark-submit --master yarn --deploy-mode client  --num-executors 3 --executor-cores 10  --executor-memory 20G --driver-memory 5G  --queue demo_dm  --class xgboost.SparkTraining  xgboostDemo.jar






 

四 XGBoost与LR的结合
XGBoost+LR结合的思想源于facebook的研究论文[5],使用树模型来做特征选择，最后用LR来输出CTR分数，充分利用了两种模型的优点，实践证明，XGBoost+LR离线评估和线上AB都优于单独XGBoost。除了论文中提供的方案带来的收益外，我们还将这种stacking的想法做了发挥，工程上单独抽取出LR层，这样做有如下优点：

1、对于一些类似于ID类的非连续特征，可以单独使用LR层来承载

2、事实上很多feature extraction 强大的模型稍作处理都可以作为LR层的输入，处理得当的话，LR还是很强大的

3、通过在LR层组合不同的特征来源，方便的做到“刻画”和“泛化”的结合，类似于deep and wide这样的思想

4、LR本身的优势，适合大规模并行，online learning算法成熟等等。。。

What is Sparkling Water?
Sparkling Water allows users to combine the fast, scalable machine learning algorithms of H2O with the capabilities of Spark. With Sparkling Water, users can drive computation from Scala/R/Python and utilize the H2O Flow UI, providing an ideal machine learning platform for application developers.

https://docs.h2o.ai/h2o/latest-stable/h2o-docs/faq/sparkling-water.html#:~:text=compared%20with%20H2O%3F-,%C2%B6,H2O%20(or%20vice%20versa).