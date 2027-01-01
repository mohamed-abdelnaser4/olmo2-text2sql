@description('Short name used as a prefix for resource names.')
@minLength(1)
@maxLength(20)
param environmentName string = 'olmo2-sql'

@description('Azure region for all resources.')
param location string = resourceGroup().location

@description('Container image (linux/amd64) with an explicit version tag. Never latest.')
param containerImage string = 'ghcr.io/mohamed-abdelnaser4/olmo2-text2sql:v1'

@description('Hugging Face repo holding the single Q5_K_M GGUF.')
param hfRepo string = 'm-saied-58/olmo2-text2sql'

@description('Quantization tag passed to llama-server -hf <repo>:<quant>.')
param hfQuant string = 'Q5_K_M'

@description('Model label returned by /generate and used as llama-server --alias.')
param modelLabel string = 'olmo2-text2sql-Q5_K_M'

@description('Context window per slot; the one slot gets the full window.')
param contextTokens string = '4096'

@description('Generation token cap (longest gold SQL in the 10,000-row training sample + margin).')
param genMaxTokens string = '220'

@description('Per-IP request limit per minute enforced by the app.')
param rateLimitPerMin string = '10'

@description('Container port served by the app; must match the ingress targetPort.')
param appPort string = '8080'

var namePrefix = take(environmentName, 12)
var resourceToken = uniqueString(resourceGroup().id)
var managedEnvironmentName = 'cae-${namePrefix}-${resourceToken}'
var containerAppName = 'ca-${namePrefix}-${resourceToken}'
var appPortNumber = int(appPort)

resource managedEnvironment 'Microsoft.App/managedEnvironments@2024-10-02' = {
  name: managedEnvironmentName
  location: location
  properties: {
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource containerApp 'Microsoft.App/containerApps@2024-10-02' = {
  name: containerAppName
  location: location
  properties: {
    managedEnvironmentId: managedEnvironment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: appPortNumber
        transport: 'auto'
        allowInsecure: false
        traffic: [
          {
            latestRevision: true
            weight: 100
          }
        ]
      }
      scale: {
        minReplicas: 0
        maxReplicas: 1
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '1'
              }
            }
          }
        ]
      }
    }
    template: {
      containers: [
        {
          name: 'app'
          image: containerImage
          resources: {
            cpu: json('4.0')
            memory: '8Gi'
          }
          env: [
            {
              name: 'HF_REPO'
              value: hfRepo
            }
            {
              name: 'HF_QUANT'
              value: hfQuant
            }
            {
              name: 'MODEL_LABEL'
              value: modelLabel
            }
            {
              name: 'CONTEXT_TOKENS'
              value: contextTokens
            }
            {
              name: 'GEN_MAX_TOKENS'
              value: genMaxTokens
            }
            {
              name: 'RATE_LIMIT_PER_MIN'
              value: rateLimitPerMin
            }
            {
              name: 'APP_PORT'
              value: appPort
            }
            {
              name: 'LLAMA_SERVER_BIN'
              value: '/opt/llama/llama-server'
            }
            {
              name: 'LLAMA_CACHE'
              value: '/tmp/llama-cache'
            }
          ]
          probes: [
            {
              type: 'Startup'
              httpGet: {
                path: '/health'
                port: appPortNumber
                scheme: 'HTTP'
              }
              initialDelaySeconds: 60
              periodSeconds: 60
              timeoutSeconds: 5
              failureThreshold: 10
              successThreshold: 1
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: appPortNumber
                scheme: 'HTTP'
              }
              initialDelaySeconds: 5
              periodSeconds: 10
              timeoutSeconds: 5
              failureThreshold: 3
              successThreshold: 1
            }
            {
              type: 'Liveness'
              httpGet: {
                path: '/health'
                port: appPortNumber
                scheme: 'HTTP'
              }
              initialDelaySeconds: 60
              periodSeconds: 60
              timeoutSeconds: 5
              failureThreshold: 10
              successThreshold: 1
            }
          ]
        }
      ]
      terminationGracePeriodSeconds: 30
    }
  }
}

output CONTAINER_APP_NAME string = containerApp.name
output CONTAINER_APP_FQDN string = containerApp.properties.configuration.ingress.fqdn
output CONTAINER_APP_URL string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output MANAGED_ENVIRONMENT_NAME string = managedEnvironment.name
output AZURE_LOCATION string = location
