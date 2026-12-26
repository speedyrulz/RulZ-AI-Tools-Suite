"""The Trainer's job command: `dataset-check`, `train` and `lora-test` as steps of a workflow of the RulZ AI Tools Suite
(docs/job-contract.md and docs/workflow-steps.md in the suite repository), and `rental-end`. `train` and `lora-test` run on
this PC or on a rented vast.ai machine; every command runs here.

    <venv python> -m rulztrainer.jobs options --kind KIND
    <venv python> -m rulztrainer.jobs check   --kind KIND --request REQ.json
    <venv python> -m rulztrainer.jobs run     --kind KIND --request REQ.json --out DIR --watch-stdin

Light to import: each kind's module (jobs_data, jobs_train, jobs_test, on a rented machine jobs_vast, jobs_vast_test, and
jobs_end) is imported inside the methods, after main has
put the card into the environment."""
from __future__ import annotations

from . import __version__
from . import rulz_job as rj


def rented(request) -> bool:
    return request["where"]["place"] == "vast"


class DatasetCheck(rj.Step):
    kind = "dataset-check"

    def check(self, request, source):
        from . import jobs_data

        return jobs_data.check(request, source)

    def run(self, job):
        from . import jobs_data

        return jobs_data.run(job)


class Train(rj.Step):
    kind = "train"

    def needs_card(self, request):
        return True

    def can_rent(self, request):
        return True

    @staticmethod
    def of(job):
        from . import jobs_train, jobs_vast

        return (jobs_vast.Rented if rented(job.request) else jobs_train.Train)(job)

    def options(self):
        from . import jobs_train

        return jobs_train.options()

    def check(self, request, source):
        from . import jobs_train, jobs_vast

        return (jobs_vast if rented(request) else jobs_train).check(request, source)

    def run(self, job):
        return self.of(job).run()

    def end(self, job):
        self.of(job).end()


class LoraTest(rj.Step):
    kind = "lora-test"

    def needs_card(self, request):
        return True

    def can_rent(self, request):
        return "use" in request["where"]["rental"]  # (on the machine the training holds; none is rented for a test)

    def options(self):
        from . import jobs_test

        return jobs_test.options()

    def check(self, request, source):
        from . import jobs_test, jobs_vast_test

        return (jobs_vast_test if rented(request) else jobs_test).check(request, source)

    def run(self, job):
        from . import jobs_test, jobs_vast_test

        return (jobs_vast_test.RentedTest if rented(job.request) else jobs_test.Test)(job).run()

    def end(self, job):  # (a test on this PC is no long job: it ends with the command)
        from . import jobs_vast_test

        if rented(job.request):
            jobs_vast_test.RentedTest(job).end()


class RentalEnd(rj.Step):
    kind = "rental-end"

    def run(self, job):
        from . import jobs_end

        return jobs_end.run(job)

    def end(self, job):
        from . import jobs_end

        jobs_end.end(job)


if __name__ == "__main__":
    rj.main([DatasetCheck, Train, LoraTest, RentalEnd], __version__)
