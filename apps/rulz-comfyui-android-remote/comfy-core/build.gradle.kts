import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.jvm)
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    // Workflows and prompts are dynamic JSON, so JsonElement is part of this module's public API.
    api(libs.kotlinx.serialization.json)

    testImplementation(kotlin("test-junit"))
}

tasks.test {
    useJUnit()
    // Golden tests read real workflows from fixtures/local, which is private and not in git.
    // They are skipped when that folder is missing. See fixtures/README.md.
    val fixtures = rootProject.layout.projectDirectory.dir("fixtures")
    systemProperty("comfy.fixtures", fixtures.asFile.absolutePath)
    // -Playout.update=true accepts changed layout snapshots (see LayoutSnapshotTest).
    systemProperty("layout.update", providers.gradleProperty("layout.update").getOrElse("false"))
    inputs.dir(fixtures).optional().withPropertyName("fixtures")
}
