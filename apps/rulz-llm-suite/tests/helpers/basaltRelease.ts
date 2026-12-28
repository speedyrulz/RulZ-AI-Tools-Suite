// The release.json of Basalt v0.11.0 and its minisign signature, byte for byte as
// https://github.com/jesdga95/basalt/releases/download/v0.11.0/ serves them.
export const RELEASE_JSON = `{
  "schema": 1,
  "version": "0.11.0",
  "tag": "v0.11.0",
  "commit": "14a54d72362ff3c92d15acc19fd3054cf20bc3b6",
  "min_driver": 580,
  "assets": [
    {
      "name": "basalt-v0.11.0-linux-arm64.tar.gz",
      "platform": "linux-arm64",
      "size": 108422552,
      "sha256": "bb0a8b880d118b54238ae6a092bdcb74f05839545360c92849776731c3321bdb",
      "cuda_version": "13.0.2"
    },
    {
      "name": "basalt-v0.11.0-linux-x64.tar.gz",
      "platform": "linux-x64",
      "size": 111094181,
      "sha256": "393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc",
      "cuda_version": "13.0.2"
    },
    {
      "name": "basalt-v0.11.0-windows-arm64.zip",
      "platform": "windows-arm64",
      "size": 104911489,
      "sha256": "ea50cdd760b3433482ca5d22a0e5e05864d06523fc2e59cc18e4d6fd2f894dfc",
      "cuda_version": "13.5.0"
    },
    {
      "name": "basalt-v0.11.0-windows-x64.zip",
      "platform": "windows-x64",
      "size": 106434979,
      "sha256": "9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65",
      "cuda_version": "13.0.2"
    }
  ]
}
`

export const RELEASE_MINISIG = `untrusted comment: signature from minisign secret key
RURhA2IaIZdjqvSfVpRYZF15Mdxx6Z6SLMzL8t1QDcWnTHhCr7TY2GMgUaXHLbt9Jbr4SEl5FuHaDDHeIxafPCWGzQjdxOHgfAU=
trusted comment: basalt v0.11.0
tgbZKspdwoH7VrInNTE9vBtRoQv9AHzrgWTRz19/znHZRMdmugf3y6Z5dOk8rKp2v2w4/SiiUGDYgthxxGvmBA==
`
